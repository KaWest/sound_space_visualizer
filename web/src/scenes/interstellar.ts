// Interstellar travel: near-black space, sparse realistic stars, slow parallax,
// optional relativistic aberration and Doppler shift.

import type { Gfx, HdrTarget, Program } from "../gl/gfx";
import { mat4From3, mulMat3Vec, perspective, radians, Rng, transpose3, vec3, yawPitch } from "../gl/math";
import { generateFarStars, generateLocalStars, StarfieldRenderer } from "../gl/starfield";
import { bool, float, mod, Scene } from "./base";

const MAX_FAR = 12_000;
const MAX_LOCAL = 2_500;
const BOX = 120;
const FOV_Y = radians(60);
const BAND_NORMAL = vec3.normalize(vec3.create(), [0.25, 0.92, 0.3]);

export class InterstellarScene extends Scene {
  static override sceneName = "Interstellar";
  static override params = [
    float("density", "Star density", 0.6, 0.05, 1.0, { tooltip: "How many stars are visible" }),
    float("brightness", "Star brightness", 1.4, 0.2, 3.0),
    float("speed", "Speed", 1.0, 0, 8, { tooltip: "Forward drift speed" }),
    float("twinkle", "Twinkle", 0.15, 0, 1, { tooltip: "Base flicker, before audio" }),
    bool("band", "Galactic band", true, "Faint Milky Way band"),
    float("band_intensity", "Band intensity", 0.6, 0, 2),
    bool("relativistic", "Relativistic effects", false,
      "Aberration (stars crowd ahead) and Doppler shift (blue ahead, red behind)"),
    float("beta", "Speed (v/c)", 0.7, 0, 0.97, { tooltip: "Fraction of light speed in relativistic mode" }),
  ];
  static override mods = {
    twinkle: mod("treble", 0.8, 1.2, "Twinkle"),
    drift: mod("level", 1.5, 1.0, "Drift speed boost"),
    flare: mod("onset", 1.0, 1.0, "Star flares"),
    breath: mod("bass", 0.25, 1.5, "Exposure breath"),
  };

  private far = generateFarStars(MAX_FAR, 7);
  private stars: StarfieldRenderer;
  private band: Program;
  private rng = new Rng(3);
  private camPos = vec3.create();
  private yaw = 0;
  private pitch = radians(-8);
  beta = 0;
  private driftBoost = 0;
  private prevOnset = 0;
  flares: [number, number, number][] = []; // star index, start time, strength

  constructor(gfx: Gfx) {
    super(gfx);
    this.stars = new StarfieldRenderer(gfx, this.far, generateLocalStars(MAX_LOCAL, BOX, 8), BOX);
    this.band = gfx.program("scenes/galactic_band.frag");
  }

  /** World -> view rotation. */
  private rotation() {
    return transpose3(yawPitch(this.yaw, this.pitch));
  }

  private nFar(): number {
    return Math.floor(MAX_FAR * this.f("density"));
  }

  protected override onUpdate(dt: number): void {
    this.driftBoost += (this.mod("drift") - this.driftBoost) * (1 - Math.exp(-dt / 2.5));
    const speed = this.f("speed") * (1 + this.driftBoost);
    this.yaw += dt * 0.004;
    const rot = this.rotation();
    const forward = mulMat3Vec(transpose3(rot), [0, 0, -1]);
    for (let i = 0; i < 3; i++) this.camPos[i] = (((this.camPos[i] + forward[i] * speed * dt) % BOX) + BOX) % BOX;

    const target = this.b("relativistic") ? this.f("beta") : 0;
    this.beta += (target - this.beta) * (1 - Math.exp(-dt / 1.2));
    if (this.beta < 1e-4) this.beta = 0;

    const onset = this.mod("flare");
    if (onset > 0.6 && this.prevOnset <= 0.6) this.spawnFlare(rot, Math.min(onset, 1.5));
    this.prevOnset = onset;
    this.flares = this.flares.filter((f) => this.time - f[1] < 4);
  }

  private spawnFlare(rot: ReturnType<typeof transpose3>, strength: number): void {
    const cosMax = Math.cos(FOV_Y * 0.45);
    const candidates: number[] = [];
    for (let i = 0; i < this.nFar(); i++) {
      const o = i * 7;
      const flux = this.far[o + 4];
      if (flux <= 0.02 || flux >= 0.8) continue;
      const v = mulMat3Vec(rot, [this.far[o], this.far[o + 1], this.far[o + 2]]);
      if (-v[2] > cosMax) candidates.push(i);
    }
    if (!candidates.length) return;
    this.flares.push([candidates[this.rng.int(candidates.length)], this.time, strength]);
    this.flares = this.flares.slice(-4);
  }

  render(target: HdrTarget): void {
    const [w, h] = target.size;
    const rot = this.rotation();
    const breath = 1 + this.mod("breath");

    if (this.b("band") && this.f("band_intensity") > 0) {
      const p = this.band;
      p.set("u_inv_view", transpose3(rot));
      p.set("u_resolution", [w, h]);
      p.set("u_tan_half_fov", Math.tan(FOV_Y / 2));
      p.set("u_beta", this.beta);
      p.set("u_intensity", this.f("band_intensity") * breath);
      p.set("u_band_normal", BAND_NORMAL);
      this.gfx.fullscreen(p);
    }

    const ids = [-1, -1, -1, -1], amounts = [0, 0, 0, 0];
    this.flares.slice(-4).forEach(([idx, start, strength], i) => {
      const age = this.time - start;
      ids[i] = idx;
      amounts[i] = strength * Math.min(age / 0.08, 1) * Math.exp(-age / 0.8);
    });
    this.stars.render({
      view: mat4From3(rot), proj: perspective(FOV_Y, w / h, 0.01, 100), camPos: this.camPos,
      resolution: [w, h], time: this.time, brightness: this.f("brightness") * breath,
      twinkle: Math.min(this.f("twinkle") + this.mod("twinkle"), 1.5), beta: this.beta,
      flareIds: ids, flareAmounts: amounts,
    }, this.nFar(), Math.floor(MAX_LOCAL * this.f("density")));
  }
}
