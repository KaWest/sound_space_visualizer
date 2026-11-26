// Diagnostic scene that shows every audio feature at once.

import type { Gfx, HdrTarget, Program } from "../gl/gfx";
import { mod, Scene } from "./base";

export class AudioTestScene extends Scene {
  static override sceneName = "Audio test";
  static override mods = {
    pulse: mod("bass", 1.0, 1.3, "Core pulse"),
    flash: mod("onset", 1.0, 1.0, "Flash"),
    shimmer: mod("treble", 1.0, 1.0, "Star twinkle"),
    swirl: mod("mid", 1.0, 1.0, "Nebula swirl"),
  };

  private prog: Program;
  private swirl = 0;

  constructor(gfx: Gfx) {
    super(gfx);
    this.prog = gfx.program("scenes/audio_test.frag");
  }

  protected override onUpdate(dt: number): void {
    this.swirl += dt * this.mod("swirl");
  }

  render(target: HdrTarget): void {
    const p = this.prog;
    p.set("u_time", this.time);
    p.set("u_resolution", target.size);
    p.set("u_pulse", this.mod("pulse"));
    p.set("u_flash", this.mod("flash"));
    p.set("u_shimmer", this.mod("shimmer"));
    p.set("u_swirl", this.swirl);
    p.set("u_hue", this.audio.centroid);
    p.set("u_beat", this.audio.beatConfidence > 0.3 ? this.audio.beatPhase : 1.0);
    this.gfx.fullscreen(p);
  }
}
