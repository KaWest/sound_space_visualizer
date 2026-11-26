"""Slow approach towards a black hole with a lensed accretion disk.

The sound controls the black hole's pulsation: bass (or the detected beat, when
the tempo is steady) pulses the disk's brightness and temperature and the
photon ring, onsets send spiral density waves rippling out from the inner edge,
and, optionally, the shadow itself "breathes" a few percent. Mids speed up the
disk turbulence and treble makes the lensed stars twinkle.

The ray tracer is the most expensive scene, so it renders at a reduced internal
resolution (Quality) and is upsampled; bloom hides the difference.
"""

from __future__ import annotations

import math

import moderngl
import numpy as np
from pyglm import glm

from ..audio.analyzer import Envelope
from ..render.gfx import set_uniform
from ..render.post import HdrTarget
from .base import BoolParam, EnumParam, FloatParam, ModTarget, Scene

FOV_Y = math.radians(55.0)
DISK_IN, DISK_OUT = 3.0, 11.0
QUALITY = {  # name: (ray steps, render scale)
    "Low": (140, 0.5),
    "Medium": (200, 0.67),
    "High": (300, 0.85),
}
QUALITY_NAMES = tuple(QUALITY)
LOOKS = ("Film (warm, symmetric)", "Physical (Doppler beaming)")


class Wave:
    __slots__ = ("radius", "age", "strength")

    def __init__(self, strength: float):
        self.radius, self.age, self.strength = DISK_IN, 0.0, strength


class BlackHoleScene(Scene):
    name = "Black hole"
    params = [
        FloatParam("approach_min", "Approach time", 4.0, "Minutes from start to closest distance",
                   min=1.0, max=12.0, fmt="%.1f min"),
        FloatParam("start_dist", "Start distance", 40.0, "In Schwarzschild radii", min=15.0, max=80.0, fmt="%.0f r_s"),
        FloatParam("end_dist", "Closest distance", 9.0, min=4.0, max=20.0, fmt="%.1f r_s"),
        BoolParam("loop", "Loop approach", True, "Fade out and start over after reaching the end"),
        FloatParam("inclination", "Disk inclination", 3.0, "Camera height above the disk plane",
                   min=1.0, max=45.0, fmt="%.0f deg"),
        EnumParam("look", "Disk look", 0, options=LOOKS),
        FloatParam("pulse", "Pulsation amount", 1.0, "How strongly sound pulses the black hole", min=0.0, max=2.0),
        BoolParam("breathing", "Shadow breathing", True, "Let bass swell the shadow a few percent (artistic)"),
        EnumParam("quality", "Quality", 2, "Ray steps and internal resolution", options=QUALITY_NAMES),
    ]
    mods = {
        "pulse": ModTarget("bass", 1.0, 1.3, "Disk + ring pulse"),
        "wave": ModTarget("onset", 1.0, 1.0, "Spiral density wave"),
        "breath": ModTarget("bass", 1.0, 1.5, "Shadow breathing"),
        "flow": ModTarget("mid", 1.0, 1.0, "Turbulence speed"),
        "twinkle": ModTarget("treble", 1.0, 1.0, "Star twinkle"),
    }

    HOLD_S = 20.0   # linger at the closest point before looping
    FADE_S = 2.5

    def __init__(self, gfx):
        super().__init__(gfx)
        self.prog = gfx.program("scenes/blackhole.frag")
        self.blit = gfx.program("scenes/blit.frag")
        self.target: HdrTarget | None = None
        self.approach_t = 0.0
        self.loops = 0
        self.azimuth = 0.35
        self.flow_time = 0.0
        self.pulse_env = Envelope(0.03, 0.45)
        self.waves: list[Wave] = []
        self._prev_onset = 0.0

    # --- approach ----------------------------------------------------------
    @property
    def approach_duration(self) -> float:
        return self.values["approach_min"] * 60.0

    def distance(self) -> float:
        """Exponential ease from start to end distance: fast at first, then creeping closer."""
        v = self.values
        k = 3.0 / self.approach_duration          # within 5% of the end after the duration
        return v["end_dist"] + (v["start_dist"] - v["end_dist"]) * math.exp(-k * self.approach_t)

    def fade(self) -> float:
        if not self.values["loop"]:
            return 1.0
        t, end = self.approach_t, self.approach_duration + self.HOLD_S
        # Fade in only after a loop restart; on first start the scene crossfade handles it
        fade_in = min(t / self.FADE_S, 1.0) if self.loops > 0 else 1.0
        fade_out = min(max((end - t) / self.FADE_S, 0.0), 1.0)
        return min(fade_in, fade_out)

    def pulse_value(self) -> float:
        """Bass envelope, or a beat-locked thump when the tempo is steady."""
        bass = self.pulse_env.value
        a = self.audio
        if a.beat_confidence > 0.5:
            beat = math.exp(-a.beat_phase * 5.0) * min(a.level * 1.5, 1.0)
            return max(bass, beat * a.beat_confidence)
        return bass

    def on_update(self, dt: float) -> None:
        v = self.values
        self.approach_t += dt
        if v["loop"] and self.approach_t > self.approach_duration + self.HOLD_S:
            self.approach_t = 0.0
            self.loops += 1
        self.azimuth += dt * 0.012
        self.flow_time += dt * (0.6 + 1.6 * self.mod("flow"))
        self.pulse_env(self.mod("pulse"), dt)

        onset = self.mod("wave")
        if onset > 0.6 and self._prev_onset <= 0.6:
            self.waves.append(Wave(min(onset, 1.5)))
            self.waves = self.waves[-3:]
        self._prev_onset = onset
        for w in self.waves:
            w.age += dt
            w.radius += dt * (2.2 + 0.8 * w.age)   # accelerates outwards
        self.waves = [w for w in self.waves if w.radius < DISK_OUT + 2.0]

    def wave_uniforms(self) -> list[tuple[float, float, float]]:
        out = [(0.0, 0.0, 1.0)] * 3
        for i, w in enumerate(self.waves[-3:]):
            out[i] = (w.radius, w.strength * math.exp(-w.age / 3.0) * self.values["pulse"], 0.35 + 0.12 * w.age)
        return out

    def camera(self) -> tuple[glm.vec3, glm.mat3]:
        d = self.distance()
        el = math.radians(self.values["inclination"])
        pos = glm.vec3(math.cos(el) * math.sin(self.azimuth), math.sin(el), math.cos(el) * math.cos(self.azimuth)) * d
        # Aim a little above the hole, more so up close, so the lensed arch stays
        # in frame and the near side of the disk doesn't flood the picture
        target = glm.vec3(0.0, 0.03 * d + 2.2 * math.exp(-d / 6.0), 0.0)
        fwd = glm.normalize(target - pos)
        right = glm.normalize(glm.cross(fwd, glm.vec3(0, 1, 0)))
        up = glm.cross(right, fwd)
        return pos, glm.mat3(right, up, -fwd)   # columns: camera x, y, z (looking down -z)

    # --- render ------------------------------------------------------------
    def render(self, fbo: moderngl.Framebuffer) -> None:
        v = self.values
        steps, scale = QUALITY[QUALITY_NAMES[int(v["quality"])]]
        w, h = fbo.size
        size = (max(16, int(w * scale)), max(16, int(h * scale)))
        if self.target is None or self.target.size != size:
            if self.target is not None:
                self.target.release()
            self.target = HdrTarget(self.ctx, size, depth=False)

        pulse = self.pulse_value() * v["pulse"]
        physical = int(v["look"]) == 1
        pos, rot = self.camera()

        self.target.fbo.use()
        p = self.prog
        set_uniform(p, "u_time", self.time)
        set_uniform(p, "u_resolution", size)
        set_uniform(p, "u_cam_pos", tuple(pos))
        p["u_cam_rot"].write(rot.to_bytes())
        set_uniform(p, "u_tan_half_fov", math.tan(FOV_Y / 2))
        set_uniform(p, "u_steps", steps)
        breath = 0.03 * min(self.mod("breath"), 1.5) * v["pulse"] if v["breathing"] else 0.0
        set_uniform(p, "u_rs", 1.0 + breath)
        set_uniform(p, "u_disk_in", DISK_IN)
        set_uniform(p, "u_disk_out", DISK_OUT)
        set_uniform(p, "u_disk_temp", (9000.0 if physical else 5500.0) * (1.0 + 0.12 * pulse))
        set_uniform(p, "u_disk_gain", 0.16 * (1.0 + 0.8 * pulse))
        set_uniform(p, "u_doppler", 1.0 if physical else 0.25)
        set_uniform(p, "u_warm", 0.0 if physical else 0.9)
        set_uniform(p, "u_flow_time", self.flow_time)
        set_uniform(p, "u_ring_gain", 0.4 + 1.2 * pulse)
        set_uniform(p, "u_twinkle", min(self.mod("twinkle"), 1.0))
        waves = p.get("u_waves", None)
        if waves is not None:
            waves.write(np.array(self.wave_uniforms(), dtype="f4").tobytes())
        self.gfx.fullscreen(p)

        fbo.use()
        self.target.texture.use(3)
        set_uniform(self.blit, "u_src", 3)
        set_uniform(self.blit, "u_gain", self.fade())
        self.gfx.fullscreen(self.blit)

    def release(self) -> None:
        if self.target is not None:
            self.target.release()
