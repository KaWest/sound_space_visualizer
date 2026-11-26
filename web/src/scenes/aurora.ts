// Aurora borealis in a dark night sky, over snow-capped mountains and a still lake.

import { Envelope } from "../audio/analyzer";
import type { Gfx, HdrTarget, Program } from "../gl/gfx";
import { radians, Rng } from "../gl/math";
import { bool, choice, color, float, mod, Scene } from "./base";

const FOV_Y = radians(62);
const PITCH = radians(17);

type RGB = [number, number, number];
export const PRESETS: Record<string, [RGB, RGB, RGB]> = {
  "Classic green": [[0.2, 1.0, 0.4], [0.1, 0.85, 0.45], [0.55, 0.2, 0.55]],
  "Green + purple": [[0.15, 1.0, 0.45], [0.3, 0.45, 1.0], [0.75, 0.2, 0.95]],
  "Red storm": [[0.35, 1.0, 0.3], [1.0, 0.22, 0.18], [0.85, 0.08, 0.3]],
  "Pastel pink/blue": [[1.0, 0.45, 0.75], [0.55, 0.55, 1.0], [0.35, 0.85, 1.0]],
};
export const PRESET_NAMES = Object.keys(PRESETS);

class Surge {
  age = 0;
  constructor(public x: number, public velocity: number, public strength: number) {}
  amplitude(): number {
    return this.strength * Math.min(this.age / 0.15, 1) * Math.exp(-this.age / 1.4);
  }
}

export class AuroraScene extends Scene {
  static override sceneName = "Aurora";
  static override params = [
    float("intensity", "Intensity", 1.0, 0, 2, { tooltip: "From a faint arc (low) to a full storm (high)" }),
    choice("preset", "Colour preset", 0, PRESET_NAMES, {
      tooltip: "Sets the three colours below",
      onChange: (scene, idx) => {
        const [low, mid, high] = PRESETS[PRESET_NAMES[idx as number]];
        scene.values.col_low = [...low];
        scene.values.col_mid = [...mid];
        scene.values.col_high = [...high];
      },
    }),
    color("col_low", "Lower edge colour", PRESETS["Classic green"][0]),
    color("col_mid", "Middle colour", PRESETS["Classic green"][1]),
    color("col_high", "Top colour", PRESETS["Classic green"][2]),
    float("speed", "Curtain speed", 1.0, 0, 4),
    float("fold", "Fold amount", 1.0, 0, 2, { tooltip: "How much the curtains bend and fold" }),
    float("height", "Curtain height", 1.0, 0.4, 1.8),
    float("stars", "Star brightness", 1.0, 0, 3),
    bool("lake", "Lake reflection", true),
  ];
  static override mods = {
    brightness: mod("bass", 1.3, 1.2, "Curtain brightness"),
    folding: mod("mid", 1.5, 1.0, "Fold speed"),
    shimmer: mod("treble", 1.0, 1.0, "Ray shimmer"),
    surge: mod("onset", 1.0, 1.0, "Surge along curtain"),
    drift: mod("centroid", 1.0, 1.0, "Hue drift"),
  };

  private prog: Program;
  private rng = new Rng(17);
  private phase = 0;
  private shimmerPhase = 0;
  private bassEnv = new Envelope(0.08, 0.9); // slow release so the sky "breathes"
  surges: Surge[] = [];
  private prevOnset = 0;

  constructor(gfx: Gfx) {
    super(gfx);
    this.prog = gfx.program("scenes/aurora.frag");
  }

  protected override onUpdate(dt: number): void {
    this.phase += dt * this.f("speed") * (0.25 + 0.6 * this.mod("folding"));
    this.shimmerPhase += dt * (0.4 + 5.0 * this.mod("shimmer"));
    this.bassEnv.step(this.mod("brightness"), dt);
    const onset = this.mod("surge");
    if (onset > 0.6 && this.prevOnset <= 0.6) {
      const x = this.rng.uniform(-70, 70);
      const vel = (this.rng.random() < 0.5 ? -1 : 1) * this.rng.uniform(25, 60);
      this.surges.push(new Surge(x, vel, Math.min(onset, 1.5)));
      this.surges = this.surges.slice(-3);
    }
    this.prevOnset = onset;
    for (const s of this.surges) {
      s.age += dt;
      s.x += s.velocity * dt;
    }
    this.surges = this.surges.filter((s) => s.age < 6);
  }

  surgeUniforms(): number[] {
    const out = [0, 0, 1, 0, 0, 1, 0, 0, 1];
    this.surges.slice(-3).forEach((s, i) => out.splice(i * 3, 3, s.x, s.amplitude(), 14 + 10 * s.age));
    return out;
  }

  render(target: HdrTarget): void {
    const intensity = this.f("intensity");
    const p = this.prog;
    p.set("u_time", this.time);
    p.set("u_resolution", target.size);
    p.set("u_pitch", PITCH);
    p.set("u_tan_half_fov", Math.tan(FOV_Y / 2));
    p.set("u_glow", intensity * 0.9 * (0.55 + this.bassEnv.value));
    p.set("u_coverage", Math.min(0.42 + 0.24 * intensity, 1));
    p.set("u_phase", this.phase);
    p.set("u_fold", this.f("fold"));
    p.set("u_h0", 9);
    p.set("u_h1", 9 + 28 * this.f("height"));
    p.set("u_shimmer", Math.min(this.mod("shimmer"), 1));
    p.set("u_shimmer_phase", this.shimmerPhase);
    p.set("u_star_brightness", this.f("stars"));
    p.set("u_lake", this.b("lake") ? 1 : 0);
    p.set("u_drift", Math.min(this.mod("drift"), 1));
    p.set("u_col_low", this.c("col_low"));
    p.set("u_col_mid", this.c("col_mid"));
    p.set("u_col_high", this.c("col_high"));
    p.set("u_surge", this.surgeUniforms());
    this.gfx.fullscreen(p);
  }
}
