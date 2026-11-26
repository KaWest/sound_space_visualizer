from __future__ import annotations

import moderngl

from ..render.gfx import set_uniform
from .base import ModTarget, Scene


class AudioTestScene(Scene):
    """Diagnostic scene that shows every audio feature at once."""

    name = "Audio test"
    mods = {
        "pulse": ModTarget("bass", 1.0, 1.3, "Core pulse"),
        "flash": ModTarget("onset", 1.0, 1.0, "Flash"),
        "shimmer": ModTarget("treble", 1.0, 1.0, "Star twinkle"),
        "swirl": ModTarget("mid", 1.0, 1.0, "Nebula swirl"),
    }

    def __init__(self, gfx):
        super().__init__(gfx)
        self.prog = gfx.program("scenes/audio_test.frag")
        self.swirl = 0.0

    def on_update(self, dt: float) -> None:
        self.swirl += dt * self.mod("swirl")

    def render(self, fbo: moderngl.Framebuffer) -> None:
        fbo.use()
        p = self.prog
        set_uniform(p, "u_time", self.time)
        set_uniform(p, "u_resolution", fbo.size)
        set_uniform(p, "u_pulse", self.mod("pulse"))
        set_uniform(p, "u_flash", self.mod("flash"))
        set_uniform(p, "u_shimmer", self.mod("shimmer"))
        set_uniform(p, "u_swirl", self.swirl)
        set_uniform(p, "u_hue", self.audio.centroid)
        set_uniform(p, "u_beat", self.audio.beat_phase if self.audio.beat_confidence > 0.3 else 1.0)
        self.gfx.fullscreen(p)
