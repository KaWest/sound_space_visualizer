// HDR scene targets, dual-filter bloom, crossfade and ACES tone mapping.

import { Gfx, HdrTarget, Program } from "./gfx";

export interface RenderSettings {
  renderScale: number;
  bloomStrength: number;
  bloomThreshold: number;
  exposure: number;
  vignette: number;
  grain: number;
  crossfadeSeconds: number;
}

export const defaultRenderSettings = (): RenderSettings => ({
  renderScale: 1.0,
  bloomStrength: 0.6,
  bloomThreshold: 0.9,
  exposure: 1.0,
  vignette: 0.25,
  grain: 0.03,
  crossfadeSeconds: 1.5,
});

const MAX_BLOOM_LEVELS = 6;

export class PostProcessor {
  sceneA!: HdrTarget;
  sceneB!: HdrTarget;
  bloom: HdrTarget[] = [];
  size: [number, number] = [0, 0];
  private prefilter: Program;
  private down: Program;
  private up: Program;
  private composite: Program;

  constructor(private gfx: Gfx, size: [number, number]) {
    this.prefilter = gfx.program("post/bloom_prefilter.frag");
    this.down = gfx.program("post/bloom_down.frag");
    this.up = gfx.program("post/bloom_up.frag");
    this.composite = gfx.program("post/composite.frag");
    this.resize(size);
  }

  resize(size: [number, number]): void {
    const w0 = Math.max(16, Math.floor(size[0]));
    const h0 = Math.max(16, Math.floor(size[1]));
    if (w0 === this.size[0] && h0 === this.size[1]) return;
    for (const t of [this.sceneA, this.sceneB, ...this.bloom]) t?.release();
    const gl = this.gfx.gl;
    this.size = [w0, h0];
    this.sceneA = new HdrTarget(gl, w0, h0);
    this.sceneB = new HdrTarget(gl, w0, h0);
    this.bloom = [];
    let w = w0, h = h0;
    for (let i = 0; i < MAX_BLOOM_LEVELS; i++) {
      w = Math.max(1, w >> 1);
      h = Math.max(1, h >> 1);
      if (Math.min(w, h) < 4) break;
      this.bloom.push(new HdrTarget(gl, w, h, false));
    }
  }

  /** Bloom + composite to the default framebuffer at the given viewport size. */
  apply(viewport: [number, number], mix: number, time: number, s: RenderSettings): void {
    const gl = this.gfx.gl;
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    this.sceneA.bindTexture(0);
    this.sceneB.bindTexture(1);

    // 1. threshold + first downsample (from the crossfaded image)
    const lvl0 = this.bloom[0];
    lvl0.use();
    const p = this.prefilter;
    p.set("u_a", 0);
    p.set("u_b", 1);
    p.set("u_mix", mix);
    p.set("u_texel", [1 / this.size[0], 1 / this.size[1]]);
    p.set("u_threshold", s.bloomThreshold);
    p.set("u_knee", Math.max(0.05, s.bloomThreshold * 0.5));
    this.gfx.fullscreen(p);

    // 2. downsample chain
    for (let i = 1; i < this.bloom.length; i++) {
      const src = this.bloom[i - 1], dst = this.bloom[i];
      dst.use();
      src.bindTexture(2);
      this.down.set("u_src", 2);
      this.down.set("u_texel", [1 / src.width, 1 / src.height]);
      this.gfx.fullscreen(this.down);
    }

    // 3. upsample chain, additively accumulated into the larger level
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    for (let i = this.bloom.length - 1; i > 0; i--) {
      const src = this.bloom[i], dst = this.bloom[i - 1];
      dst.use();
      src.bindTexture(2);
      this.up.set("u_src", 2);
      this.up.set("u_texel", [1 / src.width, 1 / src.height]);
      this.gfx.fullscreen(this.up);
    }
    gl.disable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    // 4. composite to screen
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, viewport[0], viewport[1]);
    lvl0.bindTexture(2);
    const c = this.composite;
    c.set("u_a", 0);
    c.set("u_b", 1);
    c.set("u_bloom", 2);
    c.set("u_mix", mix);
    c.set("u_bloom_strength", (s.bloomStrength / Math.max(1, this.bloom.length)) * 2.0);
    c.set("u_exposure", s.exposure);
    c.set("u_vignette", s.vignette);
    c.set("u_grain", s.grain);
    c.set("u_time", time);
    this.gfx.fullscreen(c);
  }
}
