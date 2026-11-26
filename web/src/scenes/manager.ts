// Owns the scenes, the active selection and crossfades between them.

import type { AudioFeatures } from "../audio/analyzer";
import type { HdrTarget } from "../gl/gfx";
import { smoothstep } from "../gl/math";
import type { PostProcessor, RenderSettings } from "../gl/post";
import type { Scene } from "./base";

export class SceneManager {
  active = 0;
  previous: number | null = null;
  private t = 0;

  constructor(readonly scenes: Scene[], private post: PostProcessor, private settings: RenderSettings) {}

  get current(): Scene {
    return this.scenes[this.active];
  }

  get transitioning(): boolean {
    return this.previous !== null;
  }

  switch(index: number): void {
    if (index < 0 || index >= this.scenes.length || index === this.active) return;
    // Reverse a transition in progress instead of popping
    this.t = this.previous === index ? Math.max(this.settings.crossfadeSeconds - this.t, 0) : 0;
    this.previous = this.active;
    this.active = index;
  }

  update(dt: number, audio: AudioFeatures): void {
    this.current.update(dt, audio);
    if (this.previous !== null) {
      this.scenes[this.previous].update(dt, audio);
      this.t += dt;
      if (this.t >= this.settings.crossfadeSeconds) this.previous = null;
    }
  }

  /** Render into the post-processor's HDR targets. Returns the A/B mix factor. */
  render(): number {
    if (this.previous === null) {
      this.renderInto(this.current, this.post.sceneA);
      return 0;
    }
    this.renderInto(this.scenes[this.previous], this.post.sceneA);
    this.renderInto(this.current, this.post.sceneB);
    return smoothstep(this.t / Math.max(this.settings.crossfadeSeconds, 1e-3));
  }

  private renderInto(scene: Scene, target: HdrTarget): void {
    const gl = scene.gl;
    target.use();
    gl.clearColor(0, 0, 0, 1);
    gl.clearDepth(1);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    scene.render(target);
  }
}
