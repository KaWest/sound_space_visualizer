"""Interstellar travel: near-black space, sparse realistic stars, slow parallax.

Deliberately minimal and calm. Sound is subtle here: treble adds twinkle, overall
level nudges drift speed, onsets make a random star flare, bass gently breathes
the exposure. An optional relativistic mode adds aberration and Doppler shift.
"""

from __future__ import annotations

import math

from pyglm import glm
import moderngl
import numpy as np

from ..render.gfx import set_uniform
from ..render.starfield import StarfieldRenderer, StarUniforms, generate_far_stars, generate_local_stars
from .base import BoolParam, FloatParam, ModTarget, Scene

MAX_FAR = 12_000
MAX_LOCAL = 2_500
BOX = 120.0
FOV_Y = math.radians(60.0)
BAND_NORMAL = glm.normalize(glm.vec3(0.25, 0.92, 0.3))


class InterstellarScene(Scene):
    name = "Interstellar"
    params = [
        FloatParam("density", "Star density", 0.6, "How many stars are visible", min=0.05, max=1.0),
        FloatParam("brightness", "Star brightness", 1.4, min=0.2, max=3.0),
        FloatParam("speed", "Speed", 1.0, "Forward drift speed", min=0.0, max=8.0),
        FloatParam("twinkle", "Twinkle", 0.15, "Base flicker, before audio", min=0.0, max=1.0),
        BoolParam("band", "Galactic band", True, "Faint Milky Way band"),
        FloatParam("band_intensity", "Band intensity", 0.6, min=0.0, max=2.0),
        BoolParam("relativistic", "Relativistic effects", False,
                  "Aberration (stars crowd ahead) and Doppler shift (blue ahead, red behind)"),
        FloatParam("beta", "Speed (v/c)", 0.7, "Fraction of light speed in relativistic mode",
                   min=0.0, max=0.97, fmt="%.2f c"),
    ]
    mods = {
        "twinkle": ModTarget("treble", 0.8, 1.2, "Twinkle"),
        "drift": ModTarget("level", 1.5, 1.0, "Drift speed boost"),
        "flare": ModTarget("onset", 1.0, 1.0, "Star flares"),
        "breath": ModTarget("bass", 0.25, 1.5, "Exposure breath"),
    }

    def __init__(self, gfx):
        super().__init__(gfx)
        self.far = generate_far_stars(MAX_FAR, seed=7)
        self.local = generate_local_stars(MAX_LOCAL, BOX, seed=8)
        self.stars = StarfieldRenderer(gfx, self.far, self.local, box=BOX)
        self.band = gfx.program("scenes/galactic_band.frag")
        self.rng = np.random.default_rng(3)

        self.cam_pos = glm.vec3(0.0)
        self.yaw = 0.0
        self.pitch = math.radians(-8.0)
        self.beta = 0.0
        self.drift_boost = 0.0
        self._prev_onset = 0.0
        self.flares: list[tuple[int, float, float]] = []   # (star index, start time, strength)

    # ------------------------------------------------------------------
    def _rotation(self) -> glm.mat3:
        """World -> view rotation."""
        r = glm.rotate(glm.mat4(1.0), self.yaw, glm.vec3(0, 1, 0))
        r = glm.rotate(r, self.pitch, glm.vec3(1, 0, 0))
        return glm.transpose(glm.mat3(r))

    def on_update(self, dt: float) -> None:
        v = self.values
        # Slowly smoothed level -> speed boost (a few seconds, so it feels like momentum)
        self.drift_boost += (self.mod("drift") - self.drift_boost) * (1.0 - math.exp(-dt / 2.5))
        speed = v["speed"] * (1.0 + self.drift_boost)
        self.yaw += dt * 0.004
        rot = self._rotation()
        forward = glm.transpose(rot) * glm.vec3(0, 0, -1)
        self.cam_pos += forward * speed * dt
        self.cam_pos = self.cam_pos % BOX  # keep floats small; the box wraps anyway

        target_beta = v["beta"] if v["relativistic"] else 0.0
        self.beta += (target_beta - self.beta) * (1.0 - math.exp(-dt / 1.2))
        if self.beta < 1e-4:
            self.beta = 0.0

        # Onset rising edge -> flare a random visible star
        onset = self.mod("flare")
        if onset > 0.6 and self._prev_onset <= 0.6:
            self._spawn_flare(rot, min(onset, 1.5))
        self._prev_onset = onset
        self.flares = [f for f in self.flares if self.time - f[1] < 4.0]

    def _spawn_flare(self, rot: glm.mat3, strength: float) -> None:
        n = self._n_far()
        dirs = self.far[:n, :3]
        flux = self.far[:n, 4]
        m = np.array(rot.to_list(), dtype=np.float32).T  # glm is column-major
        view = dirs @ m.T
        visible = (-view[:, 2] > math.cos(FOV_Y * 0.45)) & (flux > 0.02) & (flux < 0.8)
        candidates = np.flatnonzero(visible)
        if candidates.size == 0:
            return
        idx = int(self.rng.choice(candidates))
        self.flares.append((idx, self.time, strength))
        self.flares = self.flares[-4:]

    def _n_far(self) -> int:
        return int(MAX_FAR * self.values["density"])

    # ------------------------------------------------------------------
    def render(self, fbo: moderngl.Framebuffer) -> None:
        v = self.values
        w, h = fbo.size
        rot = self._rotation()
        breath = 1.0 + self.mod("breath")

        if v["band"] and v["band_intensity"] > 0:
            p = self.band
            p["u_inv_view"].write(glm.transpose(rot).to_bytes())
            set_uniform(p, "u_resolution", (w, h))
            set_uniform(p, "u_tan_half_fov", math.tan(FOV_Y / 2))
            set_uniform(p, "u_beta", self.beta)
            set_uniform(p, "u_intensity", v["band_intensity"] * breath)
            set_uniform(p, "u_band_normal", tuple(BAND_NORMAL))
            self.gfx.fullscreen(p)

        ids = [-1.0] * 4
        amounts = [0.0] * 4
        for i, (idx, start, strength) in enumerate(self.flares[-4:]):
            age = self.time - start
            ids[i] = float(idx)
            amounts[i] = strength * min(age / 0.08, 1.0) * math.exp(-age / 0.8)

        u = StarUniforms(
            view=glm.mat4(rot),
            proj=glm.perspective(FOV_Y, w / h, 0.01, 100.0),
            cam_pos=self.cam_pos,
            resolution=(float(w), float(h)),
            time=self.time,
            brightness=v["brightness"] * breath,
            twinkle=min(v["twinkle"] + self.mod("twinkle"), 1.5),
            beta=self.beta,
            flare_ids=tuple(ids),
            flare_amounts=tuple(amounts),
        )
        self.stars.render(u, self._n_far(), int(MAX_LOCAL * v["density"]))

    def release(self) -> None:
        self.stars.release()
