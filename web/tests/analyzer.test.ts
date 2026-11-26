import { describe, expect, it } from "vitest";
import { AudioAnalyzer, FFT_SIZE } from "../src/audio/analyzer";
import { synthDemoTrack } from "../src/audio/sources";

const SR = 48_000;
const HOP = 800; // 60 fps

function run(signal: Float32Array, analyzer = new AudioAnalyzer(SR)) {
  const feats = [];
  for (let end = HOP; end <= signal.length; end += HOP) {
    feats.push(analyzer.process(signal.subarray(Math.max(0, end - FFT_SIZE), end), HOP / SR));
  }
  return feats;
}

function sine(freq: number, amp: number, seconds: number) {
  const out = new Float32Array(Math.floor(SR * seconds));
  for (let i = 0; i < out.length; i++) out[i] = amp * Math.sin((2 * Math.PI * freq * i) / SR);
  return out;
}

function noiseFloor(seconds: number, db = -75, seed = 1) {
  let s = seed;
  const rnd = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const amp = 10 ** (db / 20);
  const out = new Float32Array(Math.floor(SR * seconds));
  for (let i = 0; i < out.length; i++) out[i] = amp * Math.sqrt(-2 * Math.log(Math.max(rnd(), 1e-12))) * Math.cos(2 * Math.PI * rnd());
  return out;
}

function clickTrain(interval: number, seconds: number) {
  const sig = noiseFloor(seconds, -75, 3);
  const n = Math.floor(0.005 * SR);
  let s = 99, count = 0;
  for (let start = Math.floor(0.25 * SR); start < sig.length - n; start += Math.floor(interval * SR)) {
    for (let k = 0; k < n; k++) {
      s = (s * 1664525 + 1013904223) >>> 0;
      sig[start + k] += (s / 4294967296 - 0.5) * 1.7;
    }
    count++;
  }
  return { sig, count };
}

describe("AudioAnalyzer", () => {
  it("a bass tone only lights up bass", () => {
    const f = run(sine(60, 0.3, 2)).at(-1)!;
    expect(f.bass).toBeGreaterThan(0.7);
    expect(f.mid).toBeLessThan(0.3);
    expect(f.treble).toBeLessThan(0.3);
  });

  it("a treble tone only lights up treble", () => {
    const f = run(sine(8000, 0.3, 2)).at(-1)!;
    expect(f.treble).toBeGreaterThan(0.7);
    expect(f.bass).toBeLessThan(0.3);
  });

  it("centroid tracks pitch", () => {
    expect(run(sine(150, 0.3, 2)).at(-1)!.centroid).toBeLessThan(0.3);
    expect(run(sine(6000, 0.3, 2)).at(-1)!.centroid).toBeGreaterThan(0.7);
  });

  it("silence below the gate gives zeros", () => {
    const feats = run(noiseFloor(2, -90));
    const f = feats.at(-1)!;
    expect(f.level).toBeLessThan(0.01);
    expect(f.bass).toBeLessThan(0.01);
    expect(feats.every((x) => x.onset === 0)).toBe(true);
    expect(Math.max(...f.spectrum)).toBeLessThan(0.01);
  });

  it.each([0.01, 0.5])("auto-gain uses the full range at amplitude %s", (amp) => {
    expect(run(sine(440, amp, 3)).at(-1)!.level).toBeGreaterThan(0.8);
  });

  it("fires one onset per click", () => {
    const { sig, count } = clickTrain(0.5, 6);
    const feats = run(sig);
    let rising = 0;
    for (let i = 1; i < feats.length; i++) if (feats[i].onset > feats[i - 1].onset + 0.5) rising++;
    expect(rising).toBe(count);
  });

  it("finds the tempo of a click train", () => {
    const f = run(clickTrain(0.5, 8).sig).at(-1)!;
    expect(f.bpm).toBeGreaterThan(115);
    expect(f.bpm).toBeLessThan(125);
    expect(f.beatConfidence).toBeGreaterThan(0.5);
  });

  it("finds 120 BPM in the demo track", () => {
    const f = run(synthDemoTrack(SR, 16)).at(-1)!;
    expect(Math.abs(f.bpm - 120)).toBeLessThan(5);
  });

  it("works at 44.1 kHz too", () => {
    const sr = 44_100;
    const a = new AudioAnalyzer(sr);
    const sig = new Float32Array(sr * 2);
    for (let i = 0; i < sig.length; i++) sig[i] = 0.3 * Math.sin((2 * Math.PI * 60 * i) / sr);
    let f;
    for (let end = 735; end <= sig.length; end += 735) f = a.process(sig.subarray(Math.max(0, end - FFT_SIZE), end), 1 / 60);
    expect(f!.bass).toBeGreaterThan(0.7);
  });
});
