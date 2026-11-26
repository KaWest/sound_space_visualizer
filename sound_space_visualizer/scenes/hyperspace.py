"""Hyperspace jump: stars stretch into streaks, a flash, then a swirling tunnel.

The jump is driven by a toggle (panel checkbox or Space). `JumpDrive` is a small
state machine that turns the toggle into continuous visual values, so the toggle
can be flipped at any moment, including mid-charge (the charge reverses).

    CRUISE --on--> CHARGE (1.2 s) --> JUMP flash (0.3 s) --> TUNNEL --off--> EXIT (0.8 s) --> CRUISE
                     ^ off: charge drains back to CRUISE
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import moderngl
import numpy as np
from pyglm import glm

from ..render.gfx import set_uniform
from ..render.post import HdrTarget
from ..render.starfield import StarfieldRenderer, StarUniforms, generate_far_stars
from .base import BoolParam, ColorParam, FloatParam, ModTarget, Scene

MAX_STREAKS = 6000
FIELD_DEPTH = 160.0
FIELD_RADIUS = 90.0
V_MAX = 900.0          # top speed in field units/s
SHUTTER = 0.045        # streak length = speed * shutter
FOV_Y = math.radians(70.0)


class Phase(Enum):
    CRUISE = "Cruising (Space to jump)"
    CHARGE = "Charging hyperdrive"
    JUMP = "Jump!"
    TUNNEL = "Hyperspace"
    EXIT = "Dropping out"


@dataclass
class DriveOutput:
    speed_factor: float = 0.0   # 0 = cruise speed, 1 = V_MAX
    streak_alpha: float = 1.0
    background: float = 1.0     # static far stars
    tunnel: float = 0.0
    flash: float = 0.0
    blur: float = 0.0
    shake: float = 0.0


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


class JumpDrive:
    CHARGE_S = 1.2
    JUMP_S = 0.3
    EXIT_S = 0.8

    def __init__(self) -> None:
        self.phase = Phase.CRUISE
        self.t = 0.0          # time in current phase
        self.charge = 0.0     # 0..1 progress through CHARGE (reversible)

    def update(self, dt: float, engaged: bool) -> DriveOutput:
        ph = self.phase
        if ph == Phase.CRUISE:
            if engaged:
                self._enter(Phase.CHARGE)
        elif ph == Phase.CHARGE:
            self.charge += dt / self.CHARGE_S * (1.0 if engaged else -2.0)
            if self.charge >= 1.0:
                self.charge = 1.0
                self._enter(Phase.JUMP)
            elif self.charge <= 0.0:
                self.charge = 0.0
                self._enter(Phase.CRUISE)
        elif ph == Phase.JUMP:
            self.t += dt
            if not engaged:
                self._enter(Phase.EXIT)
            elif self.t >= self.JUMP_S:
                self._enter(Phase.TUNNEL)
        elif ph == Phase.TUNNEL:
            self.t += dt
            if not engaged:
                self._enter(Phase.EXIT)
        elif ph == Phase.EXIT:
            self.t += dt
            if self.t >= self.EXIT_S:
                self.charge = 0.0
                self._enter(Phase.CRUISE)
                if engaged:
                    self._enter(Phase.CHARGE)
        return self.output()

    def _enter(self, phase: Phase) -> None:
        self.phase = phase
        self.t = 0.0

    def output(self) -> DriveOutput:
        o = DriveOutput()
        ph = self.phase
        if ph == Phase.CHARGE:
            p = self.charge
            # Exponential acceleration: slow start, violent finish
            o.speed_factor = (math.exp(6.0 * p) - 1.0) / (math.exp(6.0) - 1.0)
            o.background = 1.0 - _smooth(p / 0.6)
            o.blur = 0.12 * p ** 3
            o.shake = 0.6 * p ** 4
        elif ph == Phase.JUMP:
            j = min(self.t / self.JUMP_S, 1.0)
            o.speed_factor = 1.0
            o.flash = 1.6 * math.sin(math.pi * min(j * 1.4, 1.0)) ** 2
            o.tunnel = _smooth((j - 0.25) / 0.75)
            o.streak_alpha = 1.0 - 0.88 * j
            o.background = 0.0
            o.blur = 0.35 * o.flash / 1.6 + 0.1
            o.shake = 1.0 - j
        elif ph == Phase.TUNNEL:
            o.speed_factor = 1.0
            o.tunnel = 1.0
            o.streak_alpha = 0.12
            o.background = 0.0
            o.blur = 0.05
            o.shake = 0.15
        elif ph == Phase.EXIT:
            e = min(self.t / self.EXIT_S, 1.0)
            o.speed_factor = math.exp(-7.0 * e) * (1.0 - e)
            o.tunnel = 1.0 - _smooth(e / 0.35)
            o.streak_alpha = 0.12 + 0.88 * _smooth(e / 0.3)
            o.background = _smooth((e - 0.4) / 0.6)
            o.flash = 0.6 * math.exp(-e * 14.0)
            o.blur = 0.2 * (1.0 - e) ** 2
            o.shake = 0.5 * (1.0 - e) ** 3
        return o


class HyperspaceScene(Scene):
    name = "Hyperspace"
    params = [
        BoolParam("jump", "Jump to hyperspace", False, "Toggle the jump (or press Space)"),
        FloatParam("density", "Star density", 0.7, min=0.1, max=1.0),
        FloatParam("cruise", "Cruise speed", 5.0, "Speed before the jump", min=0.0, max=40.0),
        ColorParam("tunnel_color", "Tunnel colour", (0.32, 0.52, 1.0)),
        FloatParam("tunnel_brightness", "Tunnel brightness", 0.7, min=0.2, max=2.5),
        BoolParam("flash", "Jump flash", True),
    ]
    mods = {
        "drift": ModTarget("level", 2.0, 1.0, "Cruise speed boost"),
        "turbulence": ModTarget("bass", 1.0, 1.2, "Tunnel turbulence"),
        "flicker": ModTarget("onset", 0.8, 1.0, "Tunnel flicker"),
        "tint": ModTarget("centroid", 0.5, 1.0, "Streak tint (blue to violet)"),
    }

    def __init__(self, gfx):
        super().__init__(gfx)
        ctx = self.ctx
        self.drive = JumpDrive()
        self.out = DriveOutput()
        rng = np.random.default_rng(11)

        # Streak field: stars in a cylinder ahead of the camera, avoiding the axis
        r = FIELD_RADIUS * np.sqrt(rng.uniform(0.004, 1.0, MAX_STREAKS))
        a = rng.uniform(0, 2 * np.pi, MAX_STREAKS)
        data = np.zeros((MAX_STREAKS, 4), dtype=np.float32)
        data[:, 0] = r * np.cos(a)
        data[:, 1] = r * np.sin(a)
        data[:, 2] = rng.uniform(0, FIELD_DEPTH, MAX_STREAKS)
        data[:, 3] = rng.random(MAX_STREAKS) ** 3   # mostly dim, a few bright
        self.streak_prog = gfx.program("hyperspace/streak.frag", vert="hyperspace/streak.vert")
        corners = np.array([0, -1, 1, -1, 0, 1, 1, 1], dtype=np.float32)
        self.corner_buf = ctx.buffer(corners.tobytes())
        self.streak_buf = ctx.buffer(data.tobytes())
        self.streak_vao = ctx.vertex_array(self.streak_prog, [
            (self.corner_buf, "2f", "in_corner"),
            (self.streak_buf, "3f 1f/i", "in_pos", "in_seed"),
        ])

        self.background = StarfieldRenderer(gfx, generate_far_stars(5000, seed=21), None)
        self.tunnel_prog = gfx.program("hyperspace/tunnel.frag")
        self.finish_prog = gfx.program("hyperspace/finish.frag")
        self.target: HdrTarget | None = None

        self.travel = 0.0
        self.speed = 0.0
        self.tunnel_phase = 0.0
        self.drift_boost = 0.0
        self.shake_rng = np.random.default_rng(5)

    @property
    def status(self) -> str:
        return self.drive.phase.value

    def on_key(self, key, keys) -> bool:
        if key == keys.SPACE:
            self.set_value("jump", not self.values["jump"])
            return True
        return False

    def on_update(self, dt: float) -> None:
        self.out = o = self.drive.update(dt, bool(self.values["jump"]))
        self.drift_boost += (self.mod("drift") - self.drift_boost) * (1.0 - math.exp(-dt / 0.6))
        cruise = self.values["cruise"] * (1.0 + self.drift_boost)
        self.speed = cruise + (V_MAX - cruise) * o.speed_factor
        self.travel = (self.travel + self.speed * dt) % 1.0e6
        self.tunnel_phase += dt * (1.6 + 1.2 * self.mod("turbulence"))

    # ------------------------------------------------------------------
    def render(self, fbo: moderngl.Framebuffer) -> None:
        ctx = self.ctx
        w, h = fbo.size
        if self.target is None or self.target.size != (w, h):
            if self.target is not None:
                self.target.release()
            self.target = HdrTarget(ctx, (w, h), depth=False)
        o = self.out
        v = self.values
        self.target.fbo.use()
        self.target.fbo.clear(0.0, 0.0, 0.0, 1.0)
        proj = glm.perspective(FOV_Y, w / h, 0.1, 500.0)

        if o.background > 0.01:
            self.background.render(StarUniforms(
                view=glm.mat4(1.0), proj=proj, cam_pos=glm.vec3(0.0), resolution=(float(w), float(h)),
                time=self.time, brightness=0.9 * o.background), n_far=5000, n_local=0)

        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        if o.tunnel > 0.01:
            p = self.tunnel_prog
            set_uniform(p, "u_time", self.time)
            set_uniform(p, "u_resolution", (w, h))
            set_uniform(p, "u_mix", o.tunnel * v["tunnel_brightness"])
            set_uniform(p, "u_phase", self.tunnel_phase)
            set_uniform(p, "u_twist", 0.6 + 0.8 * self.mod("turbulence"))
            set_uniform(p, "u_turb", self.mod("turbulence"))
            set_uniform(p, "u_flicker", self.mod("flicker"))
            set_uniform(p, "u_color", tuple(v["tunnel_color"]))
            self.gfx.fullscreen(p)

        # Streaks: white, shifting blue with speed and violet with bright sounds
        sf = o.speed_factor
        tint = self.mod("tint")
        color = glm.mix(glm.vec3(1.0), glm.vec3(0.62, 0.74, 1.0), min(sf * 1.5, 1.0))
        color = glm.mix(color, glm.vec3(0.8, 0.6, 1.0), min(tint, 1.0) * 0.6)
        p = self.streak_prog
        p["u_proj"].write(proj.to_bytes())
        set_uniform(p, "u_resolution", (float(w), float(h)))
        set_uniform(p, "u_travel", self.travel)
        set_uniform(p, "u_depth", FIELD_DEPTH)
        set_uniform(p, "u_length", min(self.speed * SHUTTER, FIELD_DEPTH * 0.6))
        set_uniform(p, "u_alpha", o.streak_alpha)
        set_uniform(p, "u_width", 1.1 * w / 1600.0 + 0.6 * sf)
        set_uniform(p, "u_tint", tuple(color))
        self.streak_vao.render(moderngl.TRIANGLE_STRIP, vertices=4,
                               instances=int(MAX_STREAKS * v["density"]))
        ctx.disable(moderngl.BLEND)
        ctx.blend_func = moderngl.DEFAULT_BLENDING

        # Final pass into the scene's HDR target: zoom blur, shake, flash
        fbo.use()
        self.target.texture.use(3)
        f = self.finish_prog
        shake = o.shake * 0.004 + self.mod("turbulence") * o.tunnel * 0.002
        set_uniform(f, "u_src", 3)
        set_uniform(f, "u_blur", o.blur)
        set_uniform(f, "u_flash", o.flash if v["flash"] else 0.0)
        set_uniform(f, "u_shake", tuple(self.shake_rng.normal(0.0, shake, 2)))
        self.gfx.fullscreen(f)

    def release(self) -> None:
        self.background.release()
        for obj in (self.streak_vao, self.streak_buf, self.corner_buf, self.target):
            if obj is not None:
                obj.release()
