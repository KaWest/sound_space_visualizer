"""Aurora borealis in a dark night sky, over mountains and a still lake.

Tunable intensity and colours (three altitude colour stops plus presets).
Sound: bass sets brightness (slow release, so it breathes), mids speed up the
folding, treble sharpens and scrolls the vertical rays, onsets send a surge of
light travelling along the curtains, and brightness of the sound drifts the hue.
"""

from __future__ import annotations

import math

import moderngl
import numpy as np

from ..audio.analyzer import Envelope
from ..render.gfx import set_uniform
from .base import BoolParam, ColorParam, EnumParam, FloatParam, ModTarget, Scene

FOV_Y = math.radians(62.0)
PITCH = math.radians(17.0)

# (low, mid, high) colour stops, linear RGB
PRESETS: dict[str, tuple[tuple[float, float, float], ...]] = {
    "Classic green": ((0.20, 1.00, 0.40), (0.10, 0.85, 0.45), (0.55, 0.20, 0.55)),
    "Green + purple": ((0.15, 1.00, 0.45), (0.30, 0.45, 1.00), (0.75, 0.20, 0.95)),
    "Red storm": ((0.35, 1.00, 0.30), (1.00, 0.22, 0.18), (0.85, 0.08, 0.30)),
    "Pastel pink/blue": ((1.00, 0.45, 0.75), (0.55, 0.55, 1.00), (0.35, 0.85, 1.00)),
}
PRESET_NAMES = tuple(PRESETS)


def _apply_preset(scene: "AuroraScene", index: int) -> None:
    low, mid, high = PRESETS[PRESET_NAMES[int(index)]]
    scene.values["col_low"] = low
    scene.values["col_mid"] = mid
    scene.values["col_high"] = high


class Surge:
    __slots__ = ("x", "velocity", "age", "strength")

    def __init__(self, x: float, velocity: float, strength: float):
        self.x, self.velocity, self.age, self.strength = x, velocity, 0.0, strength

    def amplitude(self) -> float:
        # Quick swell, slow fade
        return self.strength * min(self.age / 0.15, 1.0) * math.exp(-self.age / 1.4)


class AuroraScene(Scene):
    name = "Aurora"
    params = [
        FloatParam("intensity", "Intensity", 1.0, "From a faint arc (low) to a full storm (high)", min=0.0, max=2.0),
        EnumParam("preset", "Colour preset", 0, "Sets the three colours below", options=PRESET_NAMES,
                  on_change=_apply_preset),
        ColorParam("col_low", "Lower edge colour", PRESETS[PRESET_NAMES[0]][0]),
        ColorParam("col_mid", "Middle colour", PRESETS[PRESET_NAMES[0]][1]),
        ColorParam("col_high", "Top colour", PRESETS[PRESET_NAMES[0]][2]),
        FloatParam("speed", "Curtain speed", 1.0, min=0.0, max=4.0),
        FloatParam("fold", "Fold amount", 1.0, "How much the curtains bend and fold", min=0.0, max=2.0),
        FloatParam("height", "Curtain height", 1.0, min=0.4, max=1.8),
        FloatParam("stars", "Star brightness", 1.0, min=0.0, max=3.0),
        BoolParam("lake", "Lake reflection", True),
    ]
    mods = {
        "brightness": ModTarget("bass", 1.3, 1.2, "Curtain brightness"),
        "folding": ModTarget("mid", 1.5, 1.0, "Fold speed"),
        "shimmer": ModTarget("treble", 1.0, 1.0, "Ray shimmer"),
        "surge": ModTarget("onset", 1.0, 1.0, "Surge along curtain"),
        "drift": ModTarget("centroid", 1.0, 1.0, "Hue drift"),
    }

    def __init__(self, gfx):
        super().__init__(gfx)
        self.prog = gfx.program("scenes/aurora.frag")
        self.rng = np.random.default_rng(17)
        self.phase = 0.0
        self.shimmer_phase = 0.0
        self.bass_env = Envelope(0.08, 0.9)   # slow release so the sky "breathes"
        self.surges: list[Surge] = []
        self._prev_onset = 0.0

    def on_update(self, dt: float) -> None:
        v = self.values
        self.phase += dt * v["speed"] * (0.25 + 0.6 * self.mod("folding"))
        self.shimmer_phase += dt * (0.4 + 5.0 * self.mod("shimmer"))
        self.bass_env(self.mod("brightness"), dt)

        onset = self.mod("surge")
        if onset > 0.6 and self._prev_onset <= 0.6:
            x = float(self.rng.uniform(-70.0, 70.0))
            vel = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(25.0, 60.0))
            self.surges.append(Surge(x, vel, min(onset, 1.5)))
            self.surges = self.surges[-3:]
        self._prev_onset = onset
        for s in self.surges:
            s.age += dt
            s.x += s.velocity * dt
        self.surges = [s for s in self.surges if s.age < 6.0]

    def surge_uniforms(self) -> list[tuple[float, float, float]]:
        out = [(0.0, 0.0, 1.0)] * 3
        for i, s in enumerate(self.surges[-3:]):
            out[i] = (s.x, s.amplitude(), 14.0 + 10.0 * s.age)
        return out

    def render(self, fbo: moderngl.Framebuffer) -> None:
        v = self.values
        w, h = fbo.size
        intensity = v["intensity"]
        p = self.prog
        set_uniform(p, "u_time", self.time)
        set_uniform(p, "u_resolution", (w, h))
        set_uniform(p, "u_pitch", PITCH)
        set_uniform(p, "u_tan_half_fov", math.tan(FOV_Y / 2))
        set_uniform(p, "u_glow", intensity * 0.9 * (0.55 + self.bass_env.value))
        set_uniform(p, "u_coverage", min(0.42 + 0.24 * intensity, 1.0))
        set_uniform(p, "u_phase", self.phase)
        set_uniform(p, "u_fold", v["fold"])
        set_uniform(p, "u_h0", 9.0)
        set_uniform(p, "u_h1", 9.0 + 28.0 * v["height"])
        set_uniform(p, "u_shimmer", min(self.mod("shimmer"), 1.0))
        set_uniform(p, "u_shimmer_phase", self.shimmer_phase)
        set_uniform(p, "u_star_brightness", v["stars"])
        set_uniform(p, "u_lake", 1.0 if v["lake"] else 0.0)
        set_uniform(p, "u_drift", min(self.mod("drift"), 1.0))
        set_uniform(p, "u_col_low", tuple(v["col_low"]))
        set_uniform(p, "u_col_mid", tuple(v["col_mid"]))
        set_uniform(p, "u_col_high", tuple(v["col_high"]))
        surges = p.get("u_surge", None)
        if surges is not None:
            surges.write(np.array(self.surge_uniforms(), dtype="f4").tobytes())
        self.gfx.fullscreen(p)
