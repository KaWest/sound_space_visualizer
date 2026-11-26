// Interplanetary travel: a calm cruise past planets and drifting debris.
// The camera stays at the origin looking down -Z; the world moves towards it.
// Planets and asteroids live in pools and respawn far ahead once passed.

import type { Gfx, HdrTarget, Program } from "../gl/gfx";
import { mat4, mat4From3, mulMat3Vec, perspective, radians, Rng, transpose3, yawPitch } from "../gl/math";
import { generateFarStars, StarfieldRenderer } from "../gl/starfield";
import { bool, float, mod, Scene } from "./base";

export const MAX_ASTEROIDS = 900;
const VARIANTS = 4;
export const ASTEROID_FAR = 1400;
const FIELD_X = 450, FIELD_Y = 300;
const MAX_DUST = 1500;
const DUST_DEPTH = 260, DUST_RADIUS = 70;
const PLANET_SPAWN_Z = -2600;
const CRUISE_SPEED = 55;
export const MAX_PLANETS = 3;
const BASE_FOV = 62;
const SUN_ELEVATION = radians(16);
const SUN_INTENSITY = 1.35;

type RGB = [number, number, number];
// kind -> list of [col_a, col_b, atmosphere colour, atmosphere strength]
const LOOKS: Record<number, [RGB, RGB, RGB, number][]> = {
  0: [[[0.5, 0.42, 0.35], [0.26, 0.23, 0.21], [0.55, 0.65, 0.9], 0.25],
    [[0.62, 0.36, 0.22], [0.32, 0.18, 0.12], [0.9, 0.6, 0.45], 0.35],
    [[0.45, 0.45, 0.47], [0.22, 0.22, 0.24], [0, 0, 0], 0]],
  1: [[[0.85, 0.7, 0.5], [0.55, 0.36, 0.25], [0.9, 0.75, 0.55], 0.6],
    [[0.55, 0.75, 0.88], [0.25, 0.42, 0.72], [0.5, 0.7, 1.0], 0.8],
    [[0.9, 0.82, 0.62], [0.72, 0.6, 0.42], [0.95, 0.85, 0.6], 0.5]],
  2: [[[0.88, 0.93, 1.0], [0.5, 0.66, 0.86], [0.6, 0.8, 1.0], 0.45]],
  3: [[[0.1, 0.07, 0.06], [1.0, 0.36, 0.08], [1.0, 0.45, 0.2], 0.5]],
};
const KIND_WEIGHTS = [0.32, 0.38, 0.16, 0.14];

export interface Planet {
  pos: [number, number, number];
  radius: number;
  kind: number;
  colA: RGB;
  colB: RGB;
  atmo: RGB;
  atmoStrength: number;
  ring: boolean;
  axis: [number, number, number];
  spinSpeed: number;
  seed: number;
  spin: number;
  extent: number;
}

function icosphere(subdivisions: number): { verts: number[][]; faces: number[][] } {
  const t = (1 + Math.sqrt(5)) / 2;
  const norm = (v: number[]) => { const n = Math.hypot(...v); return v.map((x) => x / n); };
  const verts = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
    [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]].map(norm);
  let faces = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
    [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
    [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
  for (let s = 0; s < subdivisions; s++) {
    const cache = new Map<string, number>();
    const mid = (a: number, b: number) => {
      const key = `${Math.min(a, b)},${Math.max(a, b)}`;
      if (!cache.has(key)) {
        verts.push(norm(verts[a].map((x, i) => x + verts[b][i])));
        cache.set(key, verts.length - 1);
      }
      return cache.get(key)!;
    };
    faces = faces.flatMap(([a, b, c]) => {
      const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
      return [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]];
    });
  }
  return { verts, faces };
}

/** Lumpy rock with flat-shaded faces: interleaved position + normal per vertex. */
export function makeAsteroidMesh(seed: number): Float32Array {
  const rng = new Rng(seed);
  const { verts, faces } = icosphere(2);
  const r = verts.map(() => 1);
  for (let w = 0; w < 7; w++) {
    const s = rng.uniform(1.5, 4.0);
    const k = [rng.normal() * s, rng.normal() * s, rng.normal() * s];
    const amp = rng.uniform(0.04, 0.14), ph = rng.uniform(0, 2 * Math.PI);
    verts.forEach((v, i) => (r[i] += amp * Math.sin(v[0] * k[0] + v[1] * k[1] + v[2] * k[2] + ph)));
  }
  verts.forEach((_, i) => (r[i] += rng.normal(0, 0.03)));
  const squash = [rng.uniform(0.8, 1.2), rng.uniform(0.55, 0.85), rng.uniform(0.65, 1.0)];
  const pos = verts.map((v, i) => v.map((x, j) => x * r[i] * squash[j]));
  const out = new Float32Array(faces.length * 18);
  faces.forEach(([a, b, c], f) => {
    const [p0, p1, p2] = [pos[a], pos[b], pos[c]];
    const e1 = p1.map((x, i) => x - p0[i]), e2 = p2.map((x, i) => x - p0[i]);
    const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    const nl = Math.hypot(...n);
    [p0, p1, p2].forEach((p, k) => out.set([...p, ...n.map((x) => x / nl)], f * 18 + k * 6));
  });
  return out;
}

export class InterplanetaryScene extends Scene {
  static override sceneName = "Interplanetary";
  static override params = [
    float("speed", "Base speed", 1.0, 0.1, 4, { tooltip: "Travel speed before audio" }),
    float("planet_freq", "Planet frequency", 1.0, 0.2, 3, { tooltip: "How often planets pass" }),
    float("debris", "Debris density", 0.4, 0, 1),
    float("dust", "Space dust", 0.3, 0, 1, { tooltip: "Sparse motes drifting past (0 = none)" }),
    float("shake", "Camera sway", 0.4, 0, 3),
    float("sun_angle", "Sun angle", 125, 0, 360, { tooltip: "Sun direction around you (0 = straight ahead)", step: 1 }),
    bool("nebula", "Nebula", false, "Faint coloured clouds behind the stars"),
  ];
  static override mods = {
    speed: mod("level", 0.6, 1.0, "Speed boost"),
    shake: mod("bass", 1.0, 1.5, "Camera sway"),
    punch: mod("onset", 1.0, 1.0, "FOV nudge + debris cluster"),
    sparkle: mod("treble", 1.0, 1.0, "Dust glint"),
    hue: mod("centroid", 1.0, 1.0, "Nebula hue"),
  };

  private rng = new Rng(42);
  private planetProg: Program;
  private planetVao: WebGLVertexArrayObject;
  planets: Planet[] = [];
  planetsSpawned = 0;
  private spawnTimer = 0;
  private lastSide = 0;

  private astProg: Program;
  astPos = new Float32Array(MAX_ASTEROIDS * 3);
  private astStatic = new Float32Array(MAX_ASTEROIDS * 6); // scale, axis xyz, spin, seed
  private astInst: WebGLBuffer[] = [];
  private astVaos: WebGLVertexArrayObject[] = [];
  private astCounts: number[] = [];
  private instData = new Float32Array((Math.ceil(MAX_ASTEROIDS / VARIANTS) + 1) * 9);

  private dustProg: Program;
  private dustVao: WebGLVertexArrayObject;
  private stars: StarfieldRenderer;
  private backdrop: Program;

  speed = 0;
  private travel = 0;
  private speedBoost = 0;
  private shakeEnv = 0;
  private punch = 0;
  private hue = 0.6;
  private prevOnset = 0;
  burstCooldown = 0;
  private viewRot = transpose3(yawPitch(0, 0)); // world -> view

  constructor(gfx: Gfx) {
    super(gfx);
    const gl = this.gl;
    this.planetProg = gfx.program("interplanetary/planet.frag", "interplanetary/planet.vert");
    this.planetVao = gfx.vao(this.planetProg, [
      { buffer: gfx.buffer(new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1])), attrs: [["in_corner", 2]] },
    ]);

    this.astProg = gfx.program("interplanetary/asteroid.frag", "interplanetary/asteroid.vert");
    for (let i = 0; i < MAX_ASTEROIDS; i++) {
      this.astPos[i * 3 + 2] = this.rng.uniform(-ASTEROID_FAR, 0);
      [this.astPos[i * 3], this.astPos[i * 3 + 1]] = this.randomXY();
      const ax = [this.rng.normal(), this.rng.normal(), this.rng.normal()];
      const an = Math.hypot(...ax) || 1;
      this.astStatic.set([Math.min(0.5 * (1 - this.rng.random()) ** (-1 / 1.7), 16),
        ax[0] / an, ax[1] / an, ax[2] / an, this.rng.uniform(-1.2, 1.2), this.rng.random()], i * 6);
    }
    for (let v = 0; v < VARIANTS; v++) {
      const mesh = makeAsteroidMesh(100 + v);
      const ibuf = gl.createBuffer()!;
      gl.bindBuffer(gl.ARRAY_BUFFER, ibuf);
      gl.bufferData(gl.ARRAY_BUFFER, this.instData.byteLength, gl.DYNAMIC_DRAW);
      this.astInst.push(ibuf);
      this.astVaos.push(gfx.vao(this.astProg, [
        { buffer: gfx.buffer(mesh), attrs: [["in_position", 3], ["in_normal", 3]] },
        { buffer: ibuf, attrs: [["i_pos", 3], ["i_scale", 1], ["i_axis", 3], ["i_spin", 1], ["i_seed", 1]], instanced: true },
      ]));
      this.astCounts.push(mesh.length / 6);
    }

    this.dustProg = gfx.program("hyperspace/streak.frag", "hyperspace/streak.vert");
    const dust = new Float32Array(MAX_DUST * 4);
    for (let i = 0; i < MAX_DUST; i++) {
      const r = DUST_RADIUS * Math.sqrt(this.rng.uniform(0.02, 1)), a = this.rng.uniform(0, 2 * Math.PI);
      dust.set([r * Math.cos(a), r * Math.sin(a), this.rng.uniform(0, DUST_DEPTH), this.rng.random() ** 2], i * 4);
    }
    this.dustVao = gfx.vao(this.dustProg, [
      { buffer: gfx.buffer(new Float32Array([0, -1, 1, -1, 0, 1, 1, 1])), attrs: [["in_corner", 2]] },
      { buffer: gfx.buffer(dust), attrs: [["in_pos", 3], ["in_seed", 1]], instanced: true },
    ]);

    this.stars = new StarfieldRenderer(gfx, generateFarStars(6000, 31), null);
    this.backdrop = gfx.program("interplanetary/backdrop.frag");

    for (const z of [-500, -1700]) this.spawnPlanet(z);
    this.spawnTimer = this.nextSpawnInterval();
  }

  /** Random lateral position, kept out of a clear tube along the flight path. */
  private randomXY(radius = 10, x?: number, y?: number): [number, number] {
    x ??= this.rng.uniform(-FIELD_X, FIELD_X);
    y ??= this.rng.uniform(-FIELD_Y, FIELD_Y);
    const d = Math.hypot(x, y);
    if (d < radius) {
      const ang = d > 1e-6 ? Math.atan2(y, x) : this.rng.uniform(0, 2 * Math.PI);
      return [Math.cos(ang) * radius * 1.1, Math.sin(ang) * radius * 1.1];
    }
    return [x, y];
  }

  spawnPlanet(z?: number): Planet {
    const kind = this.rng.choice([0, 1, 2, 3], KIND_WEIGHTS);
    const looks = LOOKS[kind];
    const [colA, colB, atmo, atmoStrength] = looks[this.rng.int(looks.length)];
    const jitter = (c: RGB): RGB => c.map((x) => Math.min(Math.max(x * this.rng.uniform(0.85, 1.15), 0), 1)) as RGB;
    const radius = kind !== 1 ? this.rng.uniform(25, 60) : this.rng.uniform(60, 140);
    const ring = this.rng.random() < (kind === 1 ? 0.55 : 0.15);
    // Alternate sides so consecutive planets don't overlap
    const side = this.lastSide + Math.PI + this.rng.uniform(-1, 1);
    this.lastSide = side;
    const extent = radius * (ring ? 2.4 : 1.25);
    const offset = extent + this.rng.uniform(70, 260);
    const tilt = [this.rng.normal(0, 0.35), 1, this.rng.normal(0, 0.35)];
    const tn = Math.hypot(...tilt);
    const p: Planet = {
      pos: [Math.cos(side) * offset, Math.sin(side) * offset * 0.6, z ?? PLANET_SPAWN_Z],
      radius, kind, colA: jitter(colA), colB: jitter(colB), atmo, atmoStrength, ring,
      axis: [tilt[0] / tn, tilt[1] / tn, tilt[2] / tn],
      spinSpeed: this.rng.uniform(0.02, 0.08), seed: this.rng.random(), spin: this.rng.uniform(0, 6.28), extent,
    };
    this.planets.push(p);
    this.planetsSpawned++;
    return p;
  }

  private nextSpawnInterval(): number {
    return this.rng.uniform(18, 30) / this.f("planet_freq");
  }

  nActive(): number {
    return Math.floor(MAX_ASTEROIDS * this.f("debris"));
  }

  /** Send a small cluster of debris into view: re-use the farthest asteroids. */
  burst(count = 25): void {
    const n = this.nActive();
    if (!n) return;
    const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => this.astPos[a * 3 + 2] - this.astPos[b * 3 + 2]).slice(0, count);
    for (const i of idx) {
      const z = this.rng.uniform(-300, -120);
      const half = Math.tan(radians(BASE_FOV / 2)) * Math.abs(z);
      const [x, y] = this.randomXY(6, this.rng.uniform(-1.3, 1.3) * half, this.rng.uniform(-0.8, 0.8) * half);
      this.astPos.set([x, y, z], i * 3);
    }
  }

  protected override onUpdate(dt: number): void {
    this.speedBoost += (this.mod("speed") - this.speedBoost) * (1 - Math.exp(-dt / 0.8));
    this.speed = CRUISE_SPEED * this.f("speed") * (0.8 + this.speedBoost);
    const step = this.speed * dt;
    this.travel = (this.travel + step) % 1e6;

    for (const p of this.planets) {
      p.pos[2] += step;
      p.spin += p.spinSpeed * dt;
    }
    this.planets = this.planets.filter((p) => p.pos[2] - p.extent < 60);
    this.spawnTimer -= dt * (0.8 + this.speedBoost) * this.f("speed");
    if (this.spawnTimer <= 0) {
      if (this.planets.length < MAX_PLANETS) this.spawnPlanet();
      this.spawnTimer = this.nextSpawnInterval();
    }

    for (let i = 0; i < MAX_ASTEROIDS; i++) {
      const zi = i * 3 + 2;
      this.astPos[zi] += step;
      if (this.astPos[zi] > 40) {
        this.astPos[zi] -= ASTEROID_FAR + this.rng.uniform(0, 200);
        [this.astPos[i * 3], this.astPos[i * 3 + 1]] = this.randomXY();
      }
    }

    const onset = this.mod("punch");
    this.burstCooldown -= dt;
    if (onset > 0.7 && this.prevOnset <= 0.7) {
      this.shakeEnv = Math.max(this.shakeEnv, onset);
      if (this.burstCooldown <= 0 && this.f("debris") > 0) {
        this.burst();
        this.burstCooldown = 1.5;
      }
    }
    this.prevOnset = onset;
    this.punch += (onset - this.punch) * (1 - Math.exp(-dt / (onset > this.punch ? 0.04 : 0.35)));
    this.shakeEnv = Math.max(this.shakeEnv * Math.exp(-dt / 0.3), this.mod("shake") * 0.6);
    this.hue += (0.55 + 0.35 * Math.min(this.mod("hue"), 1) - this.hue) * (1 - Math.exp(-dt / 2));

    // Slow sway rather than a jolt
    const amp = radians(0.5) * this.f("shake") * this.shakeEnv;
    const t = this.time;
    const yaw = amp * (Math.sin(t * 5.0) * 0.6 + Math.sin(t * 8.3 + 1.3) * 0.4);
    const pitch = amp * (Math.sin(t * 6.1 + 0.7) * 0.6 + Math.sin(t * 9.7 + 2.1) * 0.4);
    this.viewRot = transpose3(yawPitch(yaw, pitch));
  }

  private sunWorld(): [number, number, number] {
    const az = radians(this.f("sun_angle"));
    return [Math.sin(az) * Math.cos(SUN_ELEVATION), Math.sin(SUN_ELEVATION), -Math.cos(az) * Math.cos(SUN_ELEVATION)];
  }

  render(target: HdrTarget): void {
    const gl = this.gl;
    const [w, h] = target.size;
    const aspect = w / h;
    const fov = radians(BASE_FOV + 2 * Math.min(this.punch, 1.5));
    const proj = perspective(fov, aspect, 0.5, 8000);
    const R = this.viewRot;
    const view = mat4From3(R);
    const sunW = this.sunWorld();
    const sunV = mulMat3Vec(R, sunW);

    // 1. backdrop: nebula + sun, then stars
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    const b = this.backdrop;
    b.set("u_inv_view", transpose3(R));
    b.set("u_time", this.time);
    b.set("u_resolution", [w, h]);
    b.set("u_tan_half_fov", [Math.tan(fov / 2) * aspect, Math.tan(fov / 2)]);
    b.set("u_sun_world", sunW);
    b.set("u_sun_intensity", SUN_INTENSITY);
    b.set("u_hue", this.hue);
    b.set("u_nebula", this.b("nebula") ? 1 : 0);
    this.gfx.fullscreen(b);
    this.stars.render({ view, proj, camPos: [0, 0, 0], resolution: [w, h], time: this.time, brightness: 0.8 }, 6000, 0);

    // 2. planets, far to near, premultiplied alpha, depth from the ray hit
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const p = this.planetProg;
    p.set("u_proj", proj);
    p.set("u_time", this.time);
    p.set("u_sun", sunV);
    p.set("u_sun_intensity", SUN_INTENSITY);
    for (const pl of [...this.planets].sort((a, b2) => a.pos[2] - b2.pos[2])) {
      const c = mulMat3Vec(R, pl.pos);
      if (c[2] > pl.extent) continue; // fully behind the camera
      p.set("u_center", c);
      p.set("u_extent", pl.extent);
      p.set("u_radius", pl.radius);
      p.set("u_kind", pl.kind);
      p.set("u_col_a", pl.colA);
      p.set("u_col_b", pl.colB);
      p.set("u_atmo", pl.atmo);
      p.set("u_atmo_strength", pl.atmoStrength);
      p.set("u_ring", pl.ring ? 1 : 0);
      p.set("u_axis", mulMat3Vec(R, pl.axis));
      p.set("u_spin", pl.spin);
      p.set("u_seed", pl.seed);
      p.use();
      gl.bindVertexArray(this.planetVao);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    // 3. asteroids (opaque)
    gl.disable(gl.BLEND);
    gl.depthFunc(gl.LESS);
    const a = this.astProg;
    a.set("u_proj", proj);
    a.set("u_view", view);
    a.set("u_time", this.time);
    a.set("u_sun", sunV);
    a.set("u_sun_intensity", SUN_INTENSITY);
    a.set("u_fade_far", ASTEROID_FAR);
    const nActive = this.nActive();
    for (let k = 0; k < VARIANTS; k++) {
      let count = 0;
      for (let i = k; i < nActive; i += VARIANTS) {
        this.instData.set(this.astPos.subarray(i * 3, i * 3 + 3), count * 9);
        this.instData.set(this.astStatic.subarray(i * 6, i * 6 + 6), count * 9 + 3);
        count++;
      }
      if (!count) continue;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.astInst[k]);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.instData, 0, count * 9);
      a.use();
      gl.bindVertexArray(this.astVaos[k]);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, this.astCounts[k], count);
    }

    // 4. dust motes: additive, depth-tested but not depth-writing
    const nDust = Math.floor(MAX_DUST * this.f("dust"));
    if (nDust) {
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      const d = this.dustProg;
      const sparkle = Math.min(this.mod("sparkle"), 1.5);
      d.set("u_proj", mat4.multiply(mat4.create(), proj, view));
      d.set("u_resolution", [w, h]);
      d.set("u_travel", this.travel);
      d.set("u_depth", DUST_DEPTH);
      d.set("u_length", Math.min(this.speed * 0.004, 0.6));
      d.set("u_alpha", 0.05 + 0.1 * sparkle);
      d.set("u_width", (0.8 * w) / 1600);
      d.set("u_tint", [1.0, 0.92, 0.8]);
      d.use();
      gl.bindVertexArray(this.dustVao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, nDust);
      gl.depthMask(true);
    }
    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  }
}
