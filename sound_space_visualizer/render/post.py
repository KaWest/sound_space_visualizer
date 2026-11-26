"""HDR scene targets, dual-filter bloom, crossfade and ACES tone mapping."""

from __future__ import annotations

from dataclasses import dataclass

import moderngl

from .gfx import Gfx, set_uniform


@dataclass
class RenderSettings:
    render_scale: float = 1.0
    bloom_strength: float = 0.6
    bloom_threshold: float = 0.9
    exposure: float = 1.0
    vignette: float = 0.25
    grain: float = 0.03
    crossfade_seconds: float = 1.5


class HdrTarget:
    def __init__(self, ctx: moderngl.Context, size: tuple[int, int], depth: bool = True):
        self.size = size
        self.texture = ctx.texture(size, 4, dtype="f2")
        self.texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.texture.repeat_x = False
        self.texture.repeat_y = False
        self.depth = ctx.depth_renderbuffer(size) if depth else None
        self.fbo = ctx.framebuffer([self.texture], self.depth)

    def release(self) -> None:
        self.fbo.release()
        self.texture.release()
        if self.depth is not None:
            self.depth.release()


class PostProcessor:
    MAX_BLOOM_LEVELS = 6

    def __init__(self, gfx: Gfx, size: tuple[int, int]):
        self.gfx = gfx
        self.ctx = gfx.ctx
        self.prefilter = gfx.program("post/bloom_prefilter.frag")
        self.down = gfx.program("post/bloom_down.frag")
        self.up = gfx.program("post/bloom_up.frag")
        self.composite = gfx.program("post/composite.frag")
        self.size = (0, 0)
        self.scene_a: HdrTarget | None = None
        self.scene_b: HdrTarget | None = None
        self.bloom: list[HdrTarget] = []
        self.resize(size)

    def resize(self, size: tuple[int, int]) -> None:
        size = (max(16, int(size[0])), max(16, int(size[1])))
        if size == self.size:
            return
        for t in [self.scene_a, self.scene_b, *self.bloom]:
            if t is not None:
                t.release()
        self.size = size
        self.scene_a = HdrTarget(self.ctx, size)
        self.scene_b = HdrTarget(self.ctx, size)
        self.bloom = []
        w, h = size
        for _ in range(self.MAX_BLOOM_LEVELS):
            w, h = max(1, w // 2), max(1, h // 2)
            if min(w, h) < 4:
                break
            self.bloom.append(HdrTarget(self.ctx, (w, h), depth=False))

    def apply(self, screen: moderngl.Framebuffer, viewport: tuple[int, int, int, int],
              mix: float, time: float, s: RenderSettings) -> None:
        ctx = self.ctx
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.scene_a.texture.use(0)
        self.scene_b.texture.use(1)

        # 1. threshold + first downsample (from the crossfaded image)
        lvl0 = self.bloom[0]
        lvl0.fbo.use()
        ctx.disable(moderngl.BLEND)
        p = self.prefilter
        set_uniform(p, "u_a", 0)
        set_uniform(p, "u_b", 1)
        set_uniform(p, "u_mix", mix)
        set_uniform(p, "u_texel", (1.0 / self.size[0], 1.0 / self.size[1]))
        set_uniform(p, "u_threshold", s.bloom_threshold)
        set_uniform(p, "u_knee", max(0.05, s.bloom_threshold * 0.5))
        self.gfx.fullscreen(p)

        # 2. downsample chain
        for src, dst in zip(self.bloom, self.bloom[1:]):
            dst.fbo.use()
            src.texture.use(2)
            set_uniform(self.down, "u_src", 2)
            set_uniform(self.down, "u_texel", (1.0 / src.size[0], 1.0 / src.size[1]))
            self.gfx.fullscreen(self.down)

        # 3. upsample chain, additively accumulated into the larger level
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        for src, dst in zip(reversed(self.bloom[1:]), reversed(self.bloom[:-1])):
            dst.fbo.use()
            src.texture.use(2)
            set_uniform(self.up, "u_src", 2)
            set_uniform(self.up, "u_texel", (1.0 / src.size[0], 1.0 / src.size[1]))
            self.gfx.fullscreen(self.up)
        ctx.disable(moderngl.BLEND)
        ctx.blend_func = moderngl.DEFAULT_BLENDING

        # 4. composite to screen
        screen.use()
        ctx.viewport = viewport
        lvl0.texture.use(2)
        c = self.composite
        set_uniform(c, "u_a", 0)
        set_uniform(c, "u_b", 1)
        set_uniform(c, "u_bloom", 2)
        set_uniform(c, "u_mix", mix)
        set_uniform(c, "u_bloom_strength", s.bloom_strength / max(1, len(self.bloom)) * 2.0)
        set_uniform(c, "u_exposure", s.exposure)
        set_uniform(c, "u_vignette", s.vignette)
        set_uniform(c, "u_grain", s.grain)
        set_uniform(c, "u_time", time)
        self.gfx.fullscreen(c)
