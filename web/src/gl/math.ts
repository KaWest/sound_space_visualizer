// Small math helpers on top of gl-matrix. Matrices are column-major Float32Arrays,
// exactly as GLSL reads them.

import { mat3, mat4, vec3 } from "gl-matrix";

export { mat3, mat4, vec3 };

export const radians = (deg: number) => (deg * Math.PI) / 180;
export const clamp = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi);
export const smoothstep = (x: number) => {
  const t = clamp(x, 0, 1);
  return t * t * (3 - 2 * t);
};

export function perspective(fovY: number, aspect: number, near: number, far: number): mat4 {
  return mat4.perspective(mat4.create(), fovY, aspect, near, far);
}

/** Rotation matrix (camera -> world) from yaw about +Y, then pitch about +X. */
export function yawPitch(yaw: number, pitch: number): mat3 {
  const m = mat4.create();
  mat4.rotateY(m, m, yaw);
  mat4.rotateX(m, m, pitch);
  return mat3.fromMat4(mat3.create(), m);
}

export function transpose3(m: mat3): mat3 {
  return mat3.transpose(mat3.create(), m);
}

export function mat4From3(m: mat3): mat4 {
  return mat4.fromValues(m[0], m[1], m[2], 0, m[3], m[4], m[5], 0, m[6], m[7], m[8], 0, 0, 0, 0, 1);
}

export function mulMat3Vec(m: mat3, v: ArrayLike<number>): vec3 {
  return vec3.transformMat3(vec3.create(), v as vec3, m);
}

/** Seedable PRNG (mulberry32) with a few numpy-like helpers. */
export class Rng {
  private s: number;
  constructor(seed: number) {
    this.s = seed >>> 0 || 1;
  }
  random(): number {
    this.s = (this.s + 0x6d2b79f5) >>> 0;
    let t = this.s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  uniform(lo: number, hi: number): number {
    return lo + (hi - lo) * this.random();
  }
  normal(mean = 0, sd = 1): number {
    const u = Math.max(this.random(), 1e-12), v = this.random();
    return mean + sd * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  int(n: number): number {
    return Math.floor(this.random() * n);
  }
  choice<T>(items: readonly T[], weights?: readonly number[]): T {
    if (!weights) return items[this.int(items.length)];
    let r = this.random() * weights.reduce((a, b) => a + b, 0);
    for (let i = 0; i < items.length; i++) {
      r -= weights[i];
      if (r <= 0) return items[i];
    }
    return items[items.length - 1];
  }
}
