// Audio sources. Each exposes the newest samples via readLatest(), like the
// Python ring buffer. Browsers need a user gesture before audio can start, so
// the app begins with the silent DemoSource and switches on request.

import { FFT_SIZE } from "./analyzer";

export interface AudioSource {
  readonly name: string;
  readonly sampleRate: number;
  error: string | null;
  readLatest(n: number): Float32Array;
  readonly suspectNoPermission: boolean;
  stop(): void;
}

/** Same synthetic 120 BPM track as the Python tests use: kick, hi-hat, chord pad. */
export function synthDemoTrack(sr = 48_000, seconds = 16): Float32Array {
  const n = Math.floor(sr * seconds);
  const sig = new Float32Array(n);
  let seed = 12345;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296 * 2 - 1;
  };
  for (let b = 0; b < seconds; b += 0.5) {
    const i0 = Math.floor(b * sr), len = Math.floor(0.25 * sr);
    for (let k = 0; k < len && i0 + k < n; k++) {
      const t = k / sr;
      sig[i0 + k] += 0.8 * Math.sin(2 * Math.PI * (50 + 80 * Math.exp(-t * 30)) * t) * Math.exp(-t * 12);
    }
  }
  for (let b = 0.25; b < seconds; b += 0.5) {
    const i0 = Math.floor(b * sr), len = Math.floor(0.05 * sr);
    for (let k = 0; k < len && i0 + k < n; k++) sig[i0 + k] += 0.15 * rand() * 1.7 * Math.exp((-k / sr) * 80);
  }
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    for (const f of [220, 277, 330]) sig[i] += 0.06 * Math.sin(2 * Math.PI * f * t) * (0.6 + 0.4 * Math.sin(2 * Math.PI * 0.125 * t));
    sig[i] = Math.max(-1, Math.min(1, sig[i]));
  }
  return sig;
}

/** Silent, clock-driven playback of the demo track (works without any permission). */
export class DemoSource implements AudioSource {
  readonly name = "Demo beat (silent)";
  readonly sampleRate = 48_000;
  error: string | null = null;
  readonly suspectNoPermission = false;
  private data = synthDemoTrack(this.sampleRate);
  private start = performance.now();
  private out = new Float32Array(FFT_SIZE);

  readLatest(n: number): Float32Array {
    if (this.out.length !== n) this.out = new Float32Array(n);
    const end = Math.floor(((performance.now() - this.start) / 1000) * this.sampleRate);
    const len = this.data.length;
    for (let i = 0; i < n; i++) this.out[i] = this.data[(((end - n + i) % len) + len) % len];
    return this.out;
  }

  stop(): void {}
}

/** Silence (e.g. after the microphone was refused). */
export class SilentSource implements AudioSource {
  readonly name = "Silence";
  readonly sampleRate = 48_000;
  readonly suspectNoPermission = false;
  constructor(public error: string | null = null) {}
  readLatest(n: number): Float32Array {
    return new Float32Array(n);
  }
  stop(): void {}
}

abstract class WebAudioSource implements AudioSource {
  abstract readonly name: string;
  error: string | null = null;
  protected analyser: AnalyserNode;
  private buf = new Float32Array(FFT_SIZE);

  constructor(protected ctx: AudioContext) {
    this.analyser = ctx.createAnalyser();
    this.analyser.fftSize = FFT_SIZE;
    this.analyser.smoothingTimeConstant = 0;
  }

  get sampleRate(): number {
    return this.ctx.sampleRate;
  }

  get suspectNoPermission(): boolean {
    return false;
  }

  readLatest(n: number): Float32Array {
    this.analyser.getFloatTimeDomainData(this.buf);
    return n === this.buf.length ? this.buf : this.buf.subarray(this.buf.length - n);
  }

  abstract stop(): void;
}

export class MicSource extends WebAudioSource {
  private stream!: MediaStream;
  private label = "default";
  private startedAt = performance.now();
  private peakSeen = 0;
  readonly deviceId: string | undefined;

  private constructor(ctx: AudioContext, deviceId?: string) {
    super(ctx);
    this.deviceId = deviceId;
  }

  static async create(deviceId?: string): Promise<MicSource> {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Microphone access needs a secure page (https:// or localhost).");
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        deviceId: deviceId ? { exact: deviceId } : undefined,
        // Raw signal: no voice processing, which would squash music dynamics
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });
    const ctx = new AudioContext();
    await ctx.resume();
    const src = new MicSource(ctx, deviceId);
    src.stream = stream;
    ctx.createMediaStreamSource(stream).connect(src.analyser);
    src.label = stream.getAudioTracks()[0]?.label || "default";
    return src;
  }

  get name(): string {
    return `Mic: ${this.label}`;
  }

  override readLatest(n: number): Float32Array {
    const out = super.readLatest(n);
    for (let i = 0; i < out.length; i += 64) this.peakSeen = Math.max(this.peakSeen, Math.abs(out[i]));
    return out;
  }

  override get suspectNoPermission(): boolean {
    return performance.now() - this.startedAt > 2000 && this.peakSeen === 0;
  }

  stop(): void {
    this.stream?.getTracks().forEach((t) => t.stop());
    void this.ctx.close();
  }
}

/** Plays an audio file (looping) through the speakers and analyzes exactly what plays. */
export class FileSource extends WebAudioSource {
  private node!: AudioBufferSourceNode;

  private constructor(ctx: AudioContext, readonly name: string) {
    super(ctx);
  }

  static async create(file: File): Promise<FileSource> {
    const ctx = new AudioContext();
    await ctx.resume();
    const buffer = await ctx.decodeAudioData(await file.arrayBuffer());
    const src = new FileSource(ctx, `File: ${file.name}`);
    src.node = ctx.createBufferSource();
    src.node.buffer = buffer;
    src.node.loop = true;
    src.node.connect(src.analyser);
    src.analyser.connect(ctx.destination);
    src.node.start();
    return src;
  }

  stop(): void {
    try {
      this.node?.stop();
    } catch {
      /* already stopped */
    }
    void this.ctx.close();
  }
}

export async function listInputDevices(): Promise<{ id: string; label: string }[]> {
  if (!navigator.mediaDevices?.enumerateDevices) return [];
  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices
    .filter((d) => d.kind === "audioinput")
    .map((d, i) => ({ id: d.deviceId, label: d.label || `Input ${i + 1}` }));
}
