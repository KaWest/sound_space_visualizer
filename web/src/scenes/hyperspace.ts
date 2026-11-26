// Hyperspace jump: stars stretch into streaks, a flash, then a swirling tunnel.
//
//   CRUISE --on--> CHARGE (1.2 s) --> JUMP flash (0.3 s) --> TUNNEL --off--> EXIT (0.8 s) --> CRUISE
//                    ^ off: charge drains back to CRUISE

import type { Gfx, Program } from "../gl/gfx";
import { HdrTarget } from "../gl/gfx";
import { mat4, perspective, radians, Rng, smoothstep } from "../gl/math";
import { generateFarStars, StarfieldRenderer } from "../gl/starfield";
import { bool, color, float, mod, Scene } from "./base";

const MAX_STREAKS = 6000;
const FIELD_DEPTH = 160;
const FIELD_RADIUS = 90;
const V_MAX = 900;
const SHUTTER = 0.045;
const FOV_Y = radians(70);

export enum Phase {
  CRUISE = "Cruising (Space to jump)",
  CHARGE = "Charging hyperdrive",
  JUMP = "Jump!",
  TUNNEL = "Hyperspace",
  EXIT = "Dropping out",
}

export interface DriveOutput {
  speedFactor: number;
  streakAlpha: number;
  background: number;
  tunnel: number;
  flash: number;
  blur: number;
  shake: number;
}

const idle = (): DriveOutput => ({ speedFactor: 0, streakAlpha: 1, background: 1, tunnel: 0, flash: 0, blur: 0, shake: 0 });

export class JumpDrive {
  static CHARGE_S = 1.2;
  static JUMP_S = 0.3;
  static EXIT_S = 0.8;
  phase = Phase.CRUISE;
  t = 0;
  charge = 0;

  update(dt: number, engaged: boolean): DriveOutput {
    switch (this.phase) {
      case Phase.CRUISE:
        if (engaged) this.enter(Phase.CHARGE);
        break;
      case Phase.CHARGE:
        this.charge += (dt / JumpDrive.CHARGE_S) * (engaged ? 1 : -2);
        if (this.charge >= 1) {
          this.charge = 1;
          this.enter(Phase.JUMP);
        } else if (this.charge <= 0) {
          this.charge = 0;
          this.enter(Phase.CRUISE);
        }
        break;
      case Phase.JUMP:
        this.t += dt;
        if (!engaged) this.enter(Phase.EXIT);
        else if (this.t >= JumpDrive.JUMP_S) this.enter(Phase.TUNNEL);
        break;
      case Phase.TUNNEL:
        this.t += dt;
        if (!engaged) this.enter(Phase.EXIT);
        break;
      case Phase.EXIT:
        this.t += dt;
        if (this.t >= JumpDrive.EXIT_S) {
          this.charge = 0;
          this.enter(Phase.CRUISE);
          if (engaged) this.enter(Phase.CHARGE);
        }
        break;
    }
    return this.output();
  }

  private enter(p: Phase): void {
    this.phase = p;
    this.t = 0;
  }

  output(): DriveOutput {
    const o = idle();
    switch (this.phase) {
      case Phase.CHARGE: {
        const p = this.charge;
        o.speedFactor = (Math.exp(6 * p) - 1) / (Math.exp(6) - 1);
        o.background = 1 - smoothstep(p / 0.6);
        o.blur = 0.12 * p ** 3;
        o.shake = 0.6 * p ** 4;
        break;
      }
      case Phase.JUMP: {
        const j = Math.min(this.t / JumpDrive.JUMP_S, 1);
        o.speedFactor = 1;
        o.flash = 1.6 * Math.sin(Math.PI * Math.min(j * 1.4, 1)) ** 2;
        o.tunnel = smoothstep((j - 0.25) / 0.75);
        o.streakAlpha = 1 - 0.88 * j;
        o.background = 0;
        o.blur = (0.35 * o.flash) / 1.6 + 0.1;
        o.shake = 1 - j;
        break;
      }
      case Phase.TUNNEL:
        Object.assign(o, { speedFactor: 1, tunnel: 1, streakAlpha: 0.12, background: 0, blur: 0.05, shake: 0.15 });
        break;
      case Phase.EXIT: {
        const e = Math.min(this.t / JumpDrive.EXIT_S, 1);
        o.speedFactor = Math.exp(-7 * e) * (1 - e);
        o.tunnel = 1 - smoothstep(e / 0.35);
        o.streakAlpha = 0.12 + 0.88 * smoothstep(e / 0.3);
        o.background = smoothstep((e - 0.4) / 0.6);
        o.flash = 0.6 * Math.exp(-e * 14);
        o.blur = 0.2 * (1 - e) ** 2;
        o.shake = 0.5 * (1 - e) ** 3;
        break;
      }
    }
    return o;
  }
}

export class HyperspaceScene extends Scene {
  static override sceneName = "Hyperspace";
  static override params = [
    bool("jump", "Jump to hyperspace", false, "Toggle the jump (or press Space)"),
    float("density", "Star density", 0.7, 0.1, 1.0),
    float("cruise", "Cruise speed", 5.0, 0, 40, { tooltip: "Speed before the jump" }),
    color("tunnel_color", "Tunnel colour", [0.32, 0.52, 1.0]),
    float("tunnel_brightness", "Tunnel brightness", 0.7, 0.2, 2.5),
    bool("flash", "Jump flash", true),
  ];
  static override mods = {
    drift: mod("level", 2.0, 1.0, "Cruise speed boost"),
    turbulence: mod("bass", 1.0, 1.2, "Tunnel turbulence"),
    flicker: mod("onset", 0.8, 1.0, "Tunnel flicker"),
    tint: mod("centroid", 0.5, 1.0, "Streak tint (blue to violet)"),
  };

  readonly drive = new JumpDrive();
  out: DriveOutput = idle();
  private streakProg: Program;
  private streakVao: WebGLVertexArrayObject;
  private background: StarfieldRenderer;
  private tunnelProg: Program;
  private finishProg: Program;
  private target: HdrTarget | null = null;
  private travel = 0;
  speed = 0;
  private tunnelPhase = 0;
  private driftBoost = 0;
  private shakeRng = new Rng(5);

  constructor(gfx: Gfx) {
    super(gfx);
    const rng = new Rng(11);
    const data = new Float32Array(MAX_STREAKS * 4);
    for (let i = 0; i < MAX_STREAKS; i++) {
      const r = FIELD_RADIUS * Math.sqrt(rng.uniform(0.004, 1.0));
      const a = rng.uniform(0, 2 * Math.PI);
      data.set([r * Math.cos(a), r * Math.sin(a), rng.uniform(0, FIELD_DEPTH), rng.random() ** 3], i * 4);
    }
    this.streakProg = gfx.program("hyperspace/streak.frag", "hyperspace/streak.vert");
    this.streakVao = gfx.vao(this.streakProg, [
      { buffer: gfx.buffer(new Float32Array([0, -1, 1, -1, 0, 1, 1, 1])), attrs: [["in_corner", 2]] },
      { buffer: gfx.buffer(data), attrs: [["in_pos", 3], ["in_seed", 1]], instanced: true },
    ]);
    this.background = new StarfieldRenderer(gfx, generateFarStars(5000, 21), null);
    this.tunnelProg = gfx.program("hyperspace/tunnel.frag");
    this.finishProg = gfx.program("hyperspace/finish.frag");
  }

  override get status(): string {
    return this.drive.phase;
  }

  override onKey(key: string): boolean {
    if (key === " ") {
      this.setValue("jump", !this.b("jump"));
      return true;
    }
    return false;
  }

  protected override onUpdate(dt: number): void {
    const o = (this.out = this.drive.update(dt, this.b("jump")));
    this.driftBoost += (this.mod("drift") - this.driftBoost) * (1 - Math.exp(-dt / 0.6));
    const cruise = this.f("cruise") * (1 + this.driftBoost);
    this.speed = cruise + (V_MAX - cruise) * o.speedFactor;
    this.travel = (this.travel + this.speed * dt) % 1e6;
    this.tunnelPhase += dt * (1.6 + 1.2 * this.mod("turbulence"));
  }

  render(fbo: HdrTarget): void {
    const gl = this.gl;
    const [w, h] = fbo.size;
    if (!this.target || this.target.width !== w || this.target.height !== h) {
      this.target?.release();
      this.target = new HdrTarget(gl, w, h, false);
    }
    const o = this.out;
    this.target.use();
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const proj = perspective(FOV_Y, w / h, 0.1, 500);

    if (o.background > 0.01) {
      this.background.render({ view: mat4.create(), proj, camPos: [0, 0, 0], resolution: [w, h], time: this.time,
        brightness: 0.9 * o.background }, 5000, 0);
    }

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    if (o.tunnel > 0.01) {
      const p = this.tunnelProg;
      p.set("u_time", this.time);
      p.set("u_resolution", [w, h]);
      p.set("u_mix", o.tunnel * this.f("tunnel_brightness"));
      p.set("u_phase", this.tunnelPhase);
      p.set("u_twist", 0.6 + 0.8 * this.mod("turbulence"));
      p.set("u_turb", this.mod("turbulence"));
      p.set("u_flicker", this.mod("flicker"));
      p.set("u_color", this.c("tunnel_color"));
      this.gfx.fullscreen(p);
    }

    // Streaks: white, shifting blue with speed and violet with bright sounds
    const sf = o.speedFactor;
    const mix = (a: number[], b: number[], t: number) => a.map((x, i) => x + (b[i] - x) * t);
    let col = mix([1, 1, 1], [0.62, 0.74, 1.0], Math.min(sf * 1.5, 1));
    col = mix(col, [0.8, 0.6, 1.0], Math.min(this.mod("tint"), 1) * 0.6);
    const p = this.streakProg;
    p.set("u_proj", proj);
    p.set("u_resolution", [w, h]);
    p.set("u_travel", this.travel);
    p.set("u_depth", FIELD_DEPTH);
    p.set("u_length", Math.min(this.speed * SHUTTER, FIELD_DEPTH * 0.6));
    p.set("u_alpha", o.streakAlpha);
    p.set("u_width", (1.1 * w) / 1600 + 0.6 * sf);
    p.set("u_tint", col);
    p.use();
    gl.bindVertexArray(this.streakVao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, Math.floor(MAX_STREAKS * this.f("density")));
    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);

    // Final pass into the scene's HDR target: zoom blur, shake, flash
    fbo.use();
    this.target.bindTexture(3);
    const f = this.finishProg;
    const shake = o.shake * 0.004 + this.mod("turbulence") * o.tunnel * 0.002;
    f.set("u_src", 3);
    f.set("u_blur", o.blur);
    f.set("u_flash", this.b("flash") ? o.flash : 0);
    f.set("u_shake", [this.shakeRng.normal(0, shake), this.shakeRng.normal(0, shake)]);
    this.gfx.fullscreen(f);
  }

  override release(): void {
    this.target?.release();
  }
}
