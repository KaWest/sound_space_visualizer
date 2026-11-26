// Port of audio/analyzer.py: turns raw audio frames into smooth, normalized features.
//
//   samples (latest 2048) -> Hann window -> FFT -> 32 log bands
//   -> level / bass / mid / treble / centroid / flux
//   -> onset detection (adaptive threshold) + beat phase
//   -> auto-gain, noise gate, asymmetric envelope smoothing

export const FFT_SIZE = 2048;
export const N_BANDS = 32;
const F_MIN = 30, F_MAX = 16_000;
const BASS: [number, number] = [30, 250];
const MID: [number, number] = [250, 4_000];
const TREBLE: [number, number] = [4_000, 16_000];
const EPS = 1e-12;

export interface AudioFeatures {
  level: number;
  bass: number;
  mid: number;
  treble: number;
  flux: number;
  onset: number; // impulse: jumps to ~1 on a transient, decays to 0
  centroid: number; // 0 = dark/low, 1 = bright/high
  beatPhase: number; // 0..1 sawtooth locked to detected tempo
  beatConfidence: number;
  bpm: number;
  levelDb: number;
  spectrum: Float32Array;
}

export const SOURCES = ["level", "bass", "mid", "treble", "flux", "onset", "centroid", "beatPhase"] as const;
export type Source = (typeof SOURCES)[number];

export function emptyFeatures(overrides: Partial<AudioFeatures> = {}): AudioFeatures {
  return {
    level: 0, bass: 0, mid: 0, treble: 0, flux: 0, onset: 0, centroid: 0,
    beatPhase: 0, beatConfidence: 0, bpm: 0, levelDb: -120,
    spectrum: new Float32Array(N_BANDS), ...overrides,
  };
}

const clamp = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi);
const mod1 = (x: number) => ((x % 1) + 1) % 1;

export class Envelope {
  value = 0;
  constructor(public attack: number, public release: number) {}
  step(x: number, dt: number): number {
    const tau = x > this.value ? this.attack : this.release;
    this.value += (x - this.value) * (1 - Math.exp(-dt / Math.max(tau, 1e-4)));
    return this.value;
  }
}

class AutoGain {
  peak: number;
  constructor(private halfLife = 6.0, private floor = 1e-4) {
    this.peak = floor;
  }
  step(x: number, dt: number): number {
    this.peak = Math.max(x, this.peak * 0.5 ** (dt / this.halfLife), this.floor);
    return x / this.peak;
  }
}

/** In-place iterative radix-2 complex FFT. */
class FFT {
  private rev: Uint32Array;
  private cos: Float64Array;
  private sin: Float64Array;
  constructor(private n: number) {
    const bits = Math.log2(n);
    this.rev = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
      let r = 0;
      for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
      this.rev[i] = r;
    }
    this.cos = new Float64Array(n / 2);
    this.sin = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) {
      this.cos[i] = Math.cos((-2 * Math.PI * i) / n);
      this.sin[i] = Math.sin((-2 * Math.PI * i) / n);
    }
  }
  transform(re: Float64Array, im: Float64Array): void {
    const n = this.n;
    for (let i = 0; i < n; i++) {
      const j = this.rev[i];
      if (j > i) {
        [re[i], re[j]] = [re[j], re[i]];
        [im[i], im[j]] = [im[j], im[i]];
      }
    }
    for (let size = 2; size <= n; size <<= 1) {
      const half = size >> 1, step = n / size;
      for (let start = 0; start < n; start += size) {
        for (let k = 0; k < half; k++) {
          const wr = this.cos[k * step], wi = this.sin[k * step];
          const a = start + k, b = a + half;
          const tr = re[b] * wr - im[b] * wi;
          const ti = re[b] * wi + im[b] * wr;
          re[b] = re[a] - tr;
          im[b] = im[a] - ti;
          re[a] += tr;
          im[a] += ti;
        }
      }
    }
  }
}

function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

export class AudioAnalyzer {
  sensitivity = 1.0;
  gateDb = -60.0;
  onsetK = 1.6;
  onsetMinInterval = 0.1;

  private window = new Float64Array(FFT_SIZE);
  private winNorm: number;
  private fft = new FFT(FFT_SIZE);
  private re = new Float64Array(FFT_SIZE);
  private im = new Float64Array(FFT_SIZE);
  private power = new Float64Array(FFT_SIZE / 2 + 1);
  private freqs = new Float64Array(FFT_SIZE / 2 + 1);
  readonly bandRanges: [number, number][] = [];

  private gain = { level: new AutoGain(), bass: new AutoGain(), mid: new AutoGain(), treble: new AutoGain() };
  private env = {
    level: new Envelope(0.01, 0.25),
    bass: new Envelope(0.01, 0.2),
    mid: new Envelope(0.015, 0.25),
    treble: new Envelope(0.005, 0.15),
    centroid: new Envelope(0.1, 0.4),
    flux: new Envelope(0.005, 0.1),
  };
  private specEnv = new Float32Array(N_BANDS);
  private specPeakDb = -60;
  private prevSpec = new Float32Array(N_BANDS);

  private fluxHist: [number, number][] = [];
  private time = 0;
  private lastOnset = -10;
  private onset = 0;
  private fluxGain = new AutoGain(8.0, 1e-3);

  private onsetTimes: number[] = [];
  private period = 0;
  private phase = 0;
  private beatConf = 0;

  constructor(readonly sampleRate = 48_000) {
    let sum = 0;
    for (let i = 0; i < FFT_SIZE; i++) {
      this.window[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (FFT_SIZE - 1));
      sum += this.window[i];
    }
    this.winNorm = 2 / sum;
    for (let k = 0; k < this.freqs.length; k++) this.freqs[k] = (k * sampleRate) / FFT_SIZE;
    const binHz = sampleRate / FFT_SIZE;
    let prevHi = 1;
    for (let i = 0; i < N_BANDS; i++) {
      const loF = F_MIN * (F_MAX / F_MIN) ** (i / N_BANDS);
      const hiF = F_MIN * (F_MAX / F_MIN) ** ((i + 1) / N_BANDS);
      const lo = Math.max(Math.floor(loF / binHz), prevHi);
      const hi = Math.max(Math.ceil(hiF / binHz), lo + 1);
      this.bandRanges.push([lo, hi]);
      prevHi = hi;
    }
  }

  private rangePower([lo, hi]: [number, number]): number {
    let s = 0;
    for (let k = 0; k < this.power.length; k++) if (this.freqs[k] >= lo && this.freqs[k] < hi) s += this.power[k];
    return s;
  }

  process(samples: Float32Array, dtIn: number): AudioFeatures {
    const dt = clamp(dtIn, 1e-4, 0.25);
    this.time += dt;
    const n = samples.length;
    const off = Math.max(0, n - FFT_SIZE);
    const pad = Math.max(0, FFT_SIZE - n);

    let sq = 0;
    for (let i = 0; i < FFT_SIZE; i++) {
      const x = i < pad ? 0 : samples[off + i - pad];
      sq += x * x;
      this.re[i] = x * this.window[i];
      this.im[i] = 0;
    }
    const rms = Math.sqrt(sq / FFT_SIZE + EPS);
    const levelDb = 20 * Math.log10(rms + EPS);
    const g = clamp((levelDb - this.gateDb) / 6, 0, 1);
    const gate = g * g * (3 - 2 * g);

    this.fft.transform(this.re, this.im);
    for (let k = 0; k < this.power.length; k++) {
      const m = Math.hypot(this.re[k], this.im[k]) * this.winNorm;
      this.power[k] = m * m;
    }

    const raw = {
      level: rms,
      bass: Math.sqrt(this.rangePower(BASS) + EPS),
      mid: Math.sqrt(this.rangePower(MID) + EPS),
      treble: Math.sqrt(this.rangePower(TREBLE) + EPS),
    };
    const names = ["level", "bass", "mid", "treble"] as const;
    if (gate > 0) for (const k of names) this.gain[k].step(raw[k], dt);
    // A band never gets more than 4x gain relative to the loudest band.
    const bandRef = 0.25 * Math.max(this.gain.bass.peak, this.gain.mid.peak, this.gain.treble.peak);
    const out: Record<string, number> = {};
    for (const k of names) {
      const ref = k === "level" ? this.gain[k].peak : Math.max(this.gain[k].peak, bandRef);
      const norm = gate > 0 ? raw[k] / ref : 0;
      out[k] = this.env[k].step(clamp(norm * this.sensitivity * gate, 0, 1.5), dt);
    }

    // Centroid on a log-frequency scale, 100 Hz -> 0, 8 kHz -> 1
    let fp = 0, ps = 0;
    for (let k = 0; k < this.power.length; k++) {
      const f = this.freqs[k];
      if (f >= 40 && f < 16_000) {
        fp += f * this.power[k];
        ps += this.power[k];
      }
    }
    const cHz = fp / (ps + EPS);
    const cNorm = clamp(Math.log(Math.max(cHz, 1) / 100) / Math.log(80), 0, 1);
    out.centroid = this.env.centroid.step(gate > 0.5 ? cNorm : this.env.centroid.value, dt);

    // 32-band spectrum, normalized against a running global peak
    const bandDb = new Float32Array(N_BANDS);
    let maxDb = -Infinity;
    this.bandRanges.forEach(([lo, hi], i) => {
      let s = 0;
      for (let k = lo; k < hi && k < this.power.length; k++) s += this.power[k];
      bandDb[i] = 10 * Math.log10(s + EPS);
      maxDb = Math.max(maxDb, bandDb[i]);
    });
    this.specPeakDb = Math.max(maxDb, this.specPeakDb - dt, -60);
    const dyn = 50;
    const spec = new Float32Array(N_BANDS);
    let flux = 0;
    const rel = 1 - Math.exp(-dt / 0.12), att = 1 - Math.exp(-dt / 0.01);
    for (let i = 0; i < N_BANDS; i++) {
      let v = clamp((bandDb[i] - (this.specPeakDb - dyn)) / dyn, 0, 1);
      v = clamp(v * gate * Math.min(this.sensitivity, 2), 0, 1);
      spec[i] = v;
      flux += Math.max(v - this.prevSpec[i], 0);
      this.specEnv[i] += (v - this.specEnv[i]) * (v > this.specEnv[i] ? att : rel);
    }
    this.prevSpec = spec;

    const onsetNow = this.detectOnset(flux, gate);
    out.flux = this.env.flux.step(clamp(this.fluxGain.step(flux, dt), 0, 1), dt);

    this.onset *= Math.exp(-dt / 0.15);
    if (onsetNow) {
      this.onset = 1;
      this.registerBeat(this.time);
    }
    if (this.period > 0) this.phase = mod1(this.phase + dt / this.period);
    if (this.time - this.lastOnset > 3) this.beatConf *= Math.exp(-dt / 2);

    return {
      level: out.level, bass: out.bass, mid: out.mid, treble: out.treble, flux: out.flux,
      onset: this.onset, centroid: out.centroid, beatPhase: this.phase,
      beatConfidence: this.beatConf, bpm: this.period > 0 ? 60 / this.period : 0,
      levelDb, spectrum: this.specEnv.slice(),
    };
  }

  private detectOnset(flux: number, gate: number): boolean {
    const hist = this.fluxHist;
    hist.push([this.time, flux]);
    while (hist.length && this.time - hist[0][0] > 1) hist.shift();
    if (hist.length < 5 || gate < 0.5) return false;
    const vals = hist.map(([, v]) => v);
    const med = median(vals);
    const mad = median(vals.map((v) => Math.abs(v - med)));
    const threshold = med + this.onsetK * mad + 0.35;
    if (flux > threshold && this.time - this.lastOnset >= this.onsetMinInterval) {
      this.lastOnset = this.time;
      return true;
    }
    return false;
  }

  private registerBeat(t: number): void {
    this.onsetTimes.push(t);
    if (this.onsetTimes.length > 16) this.onsetTimes.shift();
    if (this.onsetTimes.length < 4) return;
    const folded: number[] = [];
    for (let i = 1; i < this.onsetTimes.length; i++) {
      let ioi = this.onsetTimes[i] - this.onsetTimes[i - 1];
      while (ioi < 0.3) ioi *= 2;
      while (ioi > 1.0) ioi /= 2;
      folded.push(ioi);
    }
    const period = median(folded);
    const spread = median(folded.map((f) => Math.abs(f - period))) / period;
    this.beatConf = clamp(1 - spread * 8, 0, 1);
    if (this.beatConf > 0.3) {
      this.period = this.period === 0 ? period : 0.7 * this.period + 0.3 * period;
      const err = this.phase < 0.5 ? this.phase : this.phase - 1;
      this.phase = mod1(this.phase - 0.5 * err);
    }
  }
}
