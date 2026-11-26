// Shared star catalogue and instanced star renderer (see starfield.py for the design).

import { Gfx, Program } from "./gfx";
import { mat4, Rng } from "./math";

const STRIDE = 7; // pos xyz + local flag, flux, temperature, seed

function sampleTemperature(rng: Rng): number {
  const edges = [[2800, 4200], [4200, 6000], [6000, 9000], [9000, 14000], [14000, 30000]];
  const [lo, hi] = rng.choice(edges, [0.3, 0.35, 0.22, 0.09, 0.04]);
  return lo + rng.random() * (hi - lo);
}

function randomDirection(rng: Rng): [number, number, number] {
  const x = rng.normal(), y = rng.normal(), z = rng.normal();
  const n = Math.hypot(x, y, z) || 1;
  return [x / n, y / n, z / n];
}

/** Stars at infinity, brightest first. Magnitudes follow N(<m) ~ 10^(0.5 m); flux 1.0 == magnitude 0. */
export function generateFarStars(n: number, seed = 1, mMin = -1.0, mMax = 7.5): Float32Array {
  const rng = new Rng(seed);
  const a = 10 ** (0.5 * mMin), b = 10 ** (0.5 * mMax);
  const rows: number[][] = [];
  for (let i = 0; i < n; i++) {
    const m = Math.log10(a + rng.random() * (b - a)) / 0.5;
    rows.push([...randomDirection(rng), 0, 10 ** (-0.4 * m), sampleTemperature(rng), rng.random()]);
  }
  rows.sort((p, q) => q[4] - p[4]);
  return new Float32Array(rows.flat());
}

/** Stars in a wrapping box. Luminosity from a Pareto (power-law) distribution. */
export function generateLocalStars(n: number, box: number, seed = 2): Float32Array {
  const rng = new Rng(seed);
  const out = new Float32Array(n * STRIDE);
  for (let i = 0; i < n; i++) {
    const lum = Math.min((1 - rng.random()) ** (-1 / 1.4), 60) * 0.6;
    out.set([(rng.random() - 0.5) * box, (rng.random() - 0.5) * box, (rng.random() - 0.5) * box, 1,
      lum, sampleTemperature(rng), rng.random()], i * STRIDE);
  }
  return out;
}

export interface StarUniforms {
  view: mat4; // camera rotation only (world -> view)
  proj: mat4;
  camPos: ArrayLike<number>;
  resolution: [number, number];
  time: number;
  brightness?: number;
  twinkle?: number;
  beta?: number;
  flareIds?: number[];
  flareAmounts?: number[];
}

export class StarfieldRenderer {
  readonly prog: Program;
  private farVao: WebGLVertexArrayObject;
  private localVao: WebGLVertexArrayObject | null = null;
  readonly nFar: number;
  readonly nLocal: number;

  constructor(private gfx: Gfx, far: Float32Array, local: Float32Array | null, private box = 120.0) {
    this.prog = gfx.program("stars/star.frag", "stars/star.vert");
    const quad = gfx.buffer(new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]));
    const attrs: [string, number][] = [["in_pos", 4], ["in_flux", 1], ["in_temp", 1], ["in_seed", 1]];
    this.nFar = far.length / STRIDE;
    this.nLocal = local ? local.length / STRIDE : 0;
    this.farVao = gfx.vao(this.prog, [
      { buffer: quad, attrs: [["in_corner", 2]] },
      { buffer: gfx.buffer(far), attrs, instanced: true },
    ]);
    if (local && this.nLocal) {
      this.localVao = gfx.vao(this.prog, [
        { buffer: quad, attrs: [["in_corner", 2]] },
        { buffer: gfx.buffer(local), attrs, instanced: true },
      ]);
    }
  }

  render(u: StarUniforms, nFar: number, nLocal: number): void {
    const gl = this.gfx.gl;
    const p = this.prog;
    p.set("u_view", u.view);
    p.set("u_proj", u.proj);
    p.set("u_cam", u.camPos);
    p.set("u_box", this.box);
    p.set("u_resolution", u.resolution);
    p.set("u_time", u.time);
    p.set("u_brightness", u.brightness ?? 1);
    p.set("u_twinkle", u.twinkle ?? 0);
    p.set("u_beta", u.beta ?? 0);
    p.set("u_flare_ids", u.flareIds ?? [-1, -1, -1, -1]);
    p.set("u_flare_amounts", u.flareAmounts ?? [0, 0, 0, 0]);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    p.use();
    gl.bindVertexArray(this.farVao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, Math.min(nFar, this.nFar));
    if (this.localVao && nLocal > 0) {
      p.set("u_flare_amounts", [0, 0, 0, 0]);
      gl.bindVertexArray(this.localVao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, Math.min(nLocal, this.nLocal));
    }
    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  }
}
