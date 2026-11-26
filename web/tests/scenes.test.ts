import { describe, expect, it } from "vitest";
import { loadShaderSource } from "../src/gl/gfx";
import { JumpDrive, Phase } from "../src/scenes/hyperspace";

const DT = 1 / 60;
const run = (d: JumpDrive, seconds: number, engaged: boolean) => {
  let out = d.output();
  for (let i = 0; i < Math.round(seconds / DT); i++) out = d.update(DT, engaged);
  return out;
};

describe("JumpDrive", () => {
  it("runs a full jump cycle", () => {
    const d = new JumpDrive();
    run(d, 0.5, false);
    expect(d.phase).toBe(Phase.CRUISE);
    let out = run(d, 0.6, true);
    expect(d.phase).toBe(Phase.CHARGE);
    expect(out.speedFactor).toBeGreaterThan(0);
    expect(out.speedFactor).toBeLessThan(1);
    run(d, 0.7, true);
    out = run(d, 1.0, true);
    expect(d.phase).toBe(Phase.TUNNEL);
    expect(out.tunnel).toBe(1);
    out = run(d, 0.1, false);
    expect(d.phase).toBe(Phase.EXIT);
    out = run(d, 1.0, false);
    expect(d.phase).toBe(Phase.CRUISE);
    expect(out.tunnel).toBe(0);
  });

  it("drains a cancelled charge back to cruise", () => {
    const d = new JumpDrive();
    run(d, 0.8, true);
    const progress = d.charge;
    run(d, 0.1, false);
    expect(d.phase).toBe(Phase.CHARGE);
    expect(d.charge).toBeLessThan(progress);
    run(d, 1.0, false);
    expect(d.phase).toBe(Phase.CRUISE);
  });

  it("flashes during the jump only", () => {
    const d = new JumpDrive();
    const peak: Partial<Record<Phase, number>> = {};
    for (let i = 0; i < 240; i++) {
      const o = d.update(DT, true);
      peak[d.phase] = Math.max(peak[d.phase] ?? 0, o.flash);
    }
    expect(peak[Phase.JUMP]).toBeGreaterThan(1);
    expect(peak[Phase.CHARGE] ?? 0).toBe(0);
    expect(peak[Phase.TUNNEL]).toBe(0);
  });
});

describe("shared shaders", () => {
  it.each(["scenes/blackhole.frag", "scenes/aurora.frag", "interplanetary/planet.frag", "stars/star.vert"])(
    "%s converts to GLSL ES 3.00 with includes expanded",
    (name) => {
      const src = loadShaderSource(name);
      expect(src.startsWith("#version 300 es\nprecision highp float;")).toBe(true);
      expect(src).not.toMatch(/#include/);
      expect(src).not.toMatch(/#version 330/);
    },
  );
});
