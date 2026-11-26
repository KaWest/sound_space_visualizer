// Slow approach towards a black hole with a lensed accretion disk. Sound drives
// the pulsation: bass/beat pulses the disk and photon ring, onsets send spiral
// density waves outwards, and the shadow can "breathe" with the bass.

import { Envelope } from "../audio/analyzer";
import type { Gfx, Program } from "../gl/gfx";
import { HdrTarget } from "../gl/gfx";
import { mat3, radians, vec3 } from "../gl/math";
import { bool, choice, float, mod, Scene } from "./base";

const FOV_Y = radians(55);
export const DISK_IN = 3, DISK_OUT = 11;
export const QUALITY: Record<string, [number, number]> = { Low: [140, 0.5], Medium: [200, 0.67], High: [300, 0.85] };
export const QUALITY_NAMES = Object.keys(QUALITY);
const LOOKS = ["Film (warm, symmetric)", "Physical (Doppler beaming)"];

class Wave {
  radius = DISK_IN;
  age = 0;
  constructor(public strength: number) {}
}

export class BlackHoleScene extends Scene {
  static override sceneName = "Black hole";
  static override params = [
    float("approach_min", "Approach time (min)", 4, 1, 12, { tooltip: "Minutes from start to closest distance", step: 0.5 }),
    float("start_dist", "Start distance (r_s)", 40, 15, 80, { tooltip: "In Schwarzschild radii", step: 1 }),
    float("end_dist", "Closest distance (r_s)", 9, 4, 20),
    bool("loop", "Loop approach", true, "Fade out and start over after reaching the end"),
    float("inclination", "Disk inclination (deg)", 3, 1, 45, { tooltip: "Camera height above the disk plane", step: 1 }),
    choice("look", "Disk look", 0, LOOKS),
    float("pulse", "Pulsation amount", 1, 0, 2, { tooltip: "How strongly sound pulses the black hole" }),
    bool("breathing", "Shadow breathing", true, "Let bass swell the shadow a few percent (artistic)"),
    choice("quality", "Quality", 2, QUALITY_NAMES, { tooltip: "Ray steps and internal resolution" }),
  ];
  static override mods = {
    pulse: mod("bass", 1.0, 1.3, "Disk + ring pulse"),
    wave: mod("onset", 1.0, 1.0, "Spiral density wave"),
    breath: mod("bass", 1.0, 1.5, "Shadow breathing"),
    flow: mod("mid", 1.0, 1.0, "Turbulence speed"),
    twinkle: mod("treble", 1.0, 1.0, "Star twinkle"),
  };
  static HOLD_S = 20;
  static FADE_S = 2.5;

  private prog: Program;
  private blit: Program;
  private target: HdrTarget | null = null;
  approachT = 0;
  loops = 0;
  private azimuth = 0.35;
  private flowTime = 0;
  private pulseEnv = new Envelope(0.03, 0.45);
  waves: Wave[] = [];
  private prevOnset = 0;

  constructor(gfx: Gfx) {
    super(gfx);
    this.prog = gfx.program("scenes/blackhole.frag");
    this.blit = gfx.program("scenes/blit.frag");
  }

  get approachDuration(): number {
    return this.f("approach_min") * 60;
  }

  /** Exponential ease from start to end distance: fast at first, then creeping closer. */
  distance(): number {
    const k = 3 / this.approachDuration; // within 5% of the end after the duration
    return this.f("end_dist") + (this.f("start_dist") - this.f("end_dist")) * Math.exp(-k * this.approachT);
  }

  fade(): number {
    if (!this.b("loop")) return 1;
    const t = this.approachT, end = this.approachDuration + BlackHoleScene.HOLD_S;
    const fadeIn = this.loops > 0 ? Math.min(t / BlackHoleScene.FADE_S, 1) : 1;
    const fadeOut = Math.min(Math.max((end - t) / BlackHoleScene.FADE_S, 0), 1);
    return Math.min(fadeIn, fadeOut);
  }

  /** Bass envelope, or a beat-locked thump when the tempo is steady. */
  private pulseValue(): number {
    const bass = this.pulseEnv.value;
    const a = this.audio;
    if (a.beatConfidence > 0.5) {
      const beat = Math.exp(-a.beatPhase * 5) * Math.min(a.level * 1.5, 1);
      return Math.max(bass, beat * a.beatConfidence);
    }
    return bass;
  }

  protected override onUpdate(dt: number): void {
    this.approachT += dt;
    if (this.b("loop") && this.approachT > this.approachDuration + BlackHoleScene.HOLD_S) {
      this.approachT = 0;
      this.loops++;
    }
    this.azimuth += dt * 0.012;
    this.flowTime += dt * (0.6 + 1.6 * this.mod("flow"));
    this.pulseEnv.step(this.mod("pulse"), dt);
    const onset = this.mod("wave");
    if (onset > 0.6 && this.prevOnset <= 0.6) {
      this.waves.push(new Wave(Math.min(onset, 1.5)));
      this.waves = this.waves.slice(-3);
    }
    this.prevOnset = onset;
    for (const w of this.waves) {
      w.age += dt;
      w.radius += dt * (2.2 + 0.8 * w.age); // accelerates outwards
    }
    this.waves = this.waves.filter((w) => w.radius < DISK_OUT + 2);
  }

  waveUniforms(): number[] {
    const out = [0, 0, 1, 0, 0, 1, 0, 0, 1];
    this.waves.slice(-3).forEach((w, i) =>
      out.splice(i * 3, 3, w.radius, w.strength * Math.exp(-w.age / 3) * this.f("pulse"), 0.35 + 0.12 * w.age));
    return out;
  }

  private camera(): { pos: vec3; rot: mat3 } {
    const d = this.distance();
    const el = radians(this.f("inclination"));
    const pos = vec3.fromValues(Math.cos(el) * Math.sin(this.azimuth) * d, Math.sin(el) * d, Math.cos(el) * Math.cos(this.azimuth) * d);
    // Aim a little above the hole, more so up close
    const target = vec3.fromValues(0, 0.03 * d + 2.2 * Math.exp(-d / 6), 0);
    const fwd = vec3.normalize(vec3.create(), vec3.subtract(vec3.create(), target, pos));
    const right = vec3.normalize(vec3.create(), vec3.cross(vec3.create(), fwd, [0, 1, 0]));
    const up = vec3.cross(vec3.create(), right, fwd);
    // columns: camera x, y, z (looking down -z)
    const rot = mat3.fromValues(right[0], right[1], right[2], up[0], up[1], up[2], -fwd[0], -fwd[1], -fwd[2]);
    return { pos, rot };
  }

  render(fbo: HdrTarget): void {
    const [steps, scale] = QUALITY[QUALITY_NAMES[this.f("quality")]];
    const [w, h] = fbo.size;
    const sw = Math.max(16, Math.floor(w * scale)), sh = Math.max(16, Math.floor(h * scale));
    if (!this.target || this.target.width !== sw || this.target.height !== sh) {
      this.target?.release();
      this.target = new HdrTarget(this.gl, sw, sh, false);
    }
    const pulse = this.pulseValue() * this.f("pulse");
    const physical = this.f("look") === 1;
    const { pos, rot } = this.camera();

    this.target.use();
    const p = this.prog;
    p.set("u_time", this.time);
    p.set("u_resolution", [sw, sh]);
    p.set("u_cam_pos", pos);
    p.set("u_cam_rot", rot);
    p.set("u_tan_half_fov", Math.tan(FOV_Y / 2));
    p.set("u_steps", steps);
    const breath = this.b("breathing") ? 0.03 * Math.min(this.mod("breath"), 1.5) * this.f("pulse") : 0;
    p.set("u_rs", 1 + breath);
    p.set("u_disk_in", DISK_IN);
    p.set("u_disk_out", DISK_OUT);
    p.set("u_disk_temp", (physical ? 9000 : 5500) * (1 + 0.12 * pulse));
    p.set("u_disk_gain", 0.16 * (1 + 0.8 * pulse));
    p.set("u_doppler", physical ? 1 : 0.25);
    p.set("u_warm", physical ? 0 : 0.9);
    p.set("u_flow_time", this.flowTime);
    p.set("u_ring_gain", 0.4 + 1.2 * pulse);
    p.set("u_twinkle", Math.min(this.mod("twinkle"), 1));
    p.set("u_waves", this.waveUniforms());
    this.gfx.fullscreen(p);

    fbo.use();
    this.target.bindTexture(3);
    this.blit.set("u_src", 3);
    this.blit.set("u_gain", this.fade());
    this.gfx.fullscreen(this.blit);
  }

  override release(): void {
    this.target?.release();
  }
}
