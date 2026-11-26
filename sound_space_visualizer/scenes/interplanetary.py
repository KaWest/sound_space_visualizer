"""Interplanetary travel: a calm cruise past planets and drifting debris.

The camera stays at the origin looking down -Z; the world moves towards it.
Planets and asteroids live in pools: when one passes behind the camera it is
respawned far ahead with new parameters, so the trip never ends.

The mood is deliberately calm: black space, a still star backdrop, and only
sparse dust motes for a sense of motion (no warp-like streaks).

Sound: overall level gently raises speed (with a floor so it never stops), bass
and onsets add a subtle camera sway and field-of-view nudge, onsets also send a
small cluster of debris drifting past, treble makes the dust glint, and the
brightness of the sound tints the (optional) nebula.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import moderngl
import numpy as np
from pyglm import glm

from ..render.gfx import set_uniform
from ..render.starfield import StarfieldRenderer, StarUniforms, generate_far_stars
from .base import BoolParam, FloatParam, ModTarget, Scene

MAX_ASTEROIDS = 900
ASTEROID_VARIANTS = 4
ASTEROID_FAR = 1400.0
FIELD_X, FIELD_Y = 450.0, 300.0
MAX_DUST = 1500
DUST_DEPTH, DUST_RADIUS = 260.0, 70.0
PLANET_SPAWN_Z = -2600.0
CRUISE_SPEED = 55.0     # field units per second at base speed 1.0
MAX_PLANETS = 3
BASE_FOV = 62.0
SUN_ELEVATION = math.radians(16.0)
SUN_INTENSITY = 1.35

# kind -> list of (col_a, col_b, atmosphere colour, atmosphere strength)
PLANET_LOOKS = {
    0: [((0.50, 0.42, 0.35), (0.26, 0.23, 0.21), (0.55, 0.65, 0.9), 0.25),     # rocky
        ((0.62, 0.36, 0.22), (0.32, 0.18, 0.12), (0.9, 0.6, 0.45), 0.35),      # rust
        ((0.45, 0.45, 0.47), (0.22, 0.22, 0.24), (0.0, 0.0, 0.0), 0.0)],       # airless moon
    1: [((0.85, 0.70, 0.50), (0.55, 0.36, 0.25), (0.9, 0.75, 0.55), 0.6),      # jovian
        ((0.55, 0.75, 0.88), (0.25, 0.42, 0.72), (0.5, 0.7, 1.0), 0.8),       # ice giant
        ((0.90, 0.82, 0.62), (0.72, 0.60, 0.42), (0.95, 0.85, 0.6), 0.5)],    # pale bands
    2: [((0.88, 0.93, 1.00), (0.50, 0.66, 0.86), (0.6, 0.8, 1.0), 0.45)],     # ice
    3: [((0.10, 0.07, 0.06), (1.00, 0.36, 0.08), (1.0, 0.45, 0.2), 0.5)],     # lava
}
KIND_WEIGHTS = np.array([0.32, 0.38, 0.16, 0.14])


@dataclass
class Planet:
    pos: np.ndarray
    radius: float
    kind: int
    col_a: tuple
    col_b: tuple
    atmo: tuple
    atmo_strength: float
    ring: bool
    axis: np.ndarray
    spin_speed: float
    seed: float
    spin: float = 0.0

    @property
    def extent(self) -> float:
        return self.radius * (2.4 if self.ring else 1.25)


def make_icosphere(subdivisions: int = 2) -> tuple[np.ndarray, np.ndarray]:
    t = (1.0 + 5 ** 0.5) / 2.0
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
             (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    verts = [np.array(v, dtype=np.float64) / np.linalg.norm(v) for v in verts]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
             (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
             (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(subdivisions):
        cache: dict[tuple[int, int], int] = {}

        def mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        new = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new
    return np.array(verts), np.array(faces)


def make_asteroid_mesh(seed: int) -> np.ndarray:
    """Lumpy rock with flat-shaded faces. Returns interleaved (pos, normal) per vertex."""
    rng = np.random.default_rng(seed)
    verts, faces = make_icosphere(2)
    r = np.ones(len(verts))
    for _ in range(7):
        k = rng.normal(size=3) * rng.uniform(1.5, 4.0)
        r += rng.uniform(0.04, 0.14) * np.sin(verts @ k + rng.uniform(0, 2 * np.pi))
    r += rng.normal(0, 0.03, len(verts))
    squash = rng.uniform([0.8, 0.55, 0.65], [1.2, 0.85, 1.0])
    pos = verts * r[:, None] * squash
    tri = pos[faces]                                    # (F, 3, 3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    out = np.concatenate([tri, np.repeat(n[:, None, :], 3, axis=1)], axis=2)
    return out.reshape(-1, 6).astype(np.float32)


def _push_out_of_tube(xy: np.ndarray, radius: float, rng: np.random.Generator) -> np.ndarray:
    """Move points closer than `radius` to the flight axis out to just beyond it."""
    xy = np.asarray(xy, dtype=np.float64).copy()
    d = np.linalg.norm(xy, axis=1)
    near = d < radius
    if near.any():
        ang = np.where(d[near] > 1e-6, np.arctan2(xy[near, 1], xy[near, 0]),
                       rng.uniform(0, 2 * np.pi, near.sum()))
        r = radius * 1.1
        xy[near] = np.stack([np.cos(ang) * r, np.sin(ang) * r], axis=1)
    return xy.astype(np.float32)


class InterplanetaryScene(Scene):
    name = "Interplanetary"
    params = [
        FloatParam("speed", "Base speed", 1.0, "Travel speed before audio", min=0.1, max=4.0),
        FloatParam("planet_freq", "Planet frequency", 1.0, "How often planets pass", min=0.2, max=3.0),
        FloatParam("debris", "Debris density", 0.4, min=0.0, max=1.0),
        FloatParam("dust", "Space dust", 0.3, "Sparse motes drifting past (0 = none)", min=0.0, max=1.0),
        FloatParam("shake", "Camera sway", 0.4, min=0.0, max=3.0),
        FloatParam("sun_angle", "Sun angle", 125.0, "Sun direction around you (0 = straight ahead)",
                   min=0.0, max=360.0, fmt="%.0f deg"),
        BoolParam("nebula", "Nebula", False, "Faint coloured clouds behind the stars"),
    ]
    mods = {
        "speed": ModTarget("level", 0.6, 1.0, "Speed boost"),
        "shake": ModTarget("bass", 1.0, 1.5, "Camera sway"),
        "punch": ModTarget("onset", 1.0, 1.0, "FOV nudge + debris cluster"),
        "sparkle": ModTarget("treble", 1.0, 1.0, "Dust glint"),
        "hue": ModTarget("centroid", 1.0, 1.0, "Nebula hue"),
    }

    def __init__(self, gfx):
        super().__init__(gfx)
        ctx = self.ctx
        self.rng = np.random.default_rng(42)

        # --- planets
        self.planet_prog = gfx.program("interplanetary/planet.frag", vert="interplanetary/planet.vert")
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32)
        self.quad_buf = ctx.buffer(quad.tobytes())
        self.planet_vao = ctx.vertex_array(self.planet_prog, [(self.quad_buf, "2f", "in_corner")])
        self.planets: list[Planet] = []
        self.planets_spawned = 0
        self.spawn_timer = 0.0
        self._last_side = 0.0

        # --- asteroids: 4 mesh variants, one instance buffer each
        self.ast_prog = gfx.program("interplanetary/asteroid.frag", vert="interplanetary/asteroid.vert")
        n = MAX_ASTEROIDS
        self.ast_pos = np.zeros((n, 3), dtype=np.float32)
        self.ast_pos[:, 2] = self.rng.uniform(-ASTEROID_FAR, 0.0, n)
        self.ast_pos[:, :2] = self._random_xy(n)
        self.ast_scale = np.minimum(0.5 * (1.0 - self.rng.random(n)) ** (-1 / 1.7), 16.0).astype(np.float32)
        axis = self.rng.normal(size=(n, 3))
        self.ast_axis = (axis / np.linalg.norm(axis, axis=1, keepdims=True)).astype(np.float32)
        self.ast_spin = self.rng.uniform(-1.2, 1.2, n).astype(np.float32)
        self.ast_seed = self.rng.random(n).astype(np.float32)
        self.ast_meshes, self.ast_inst, self.ast_vaos, self.ast_counts = [], [], [], []
        for v in range(ASTEROID_VARIANTS):
            mesh = make_asteroid_mesh(100 + v)
            mbuf = ctx.buffer(mesh.tobytes())
            ibuf = ctx.buffer(reserve=(n // ASTEROID_VARIANTS + 1) * 9 * 4, dynamic=True)
            vao = ctx.vertex_array(self.ast_prog, [
                (mbuf, "3f 3f", "in_position", "in_normal"),
                (ibuf, "3f 1f 3f 1f 1f/i", "i_pos", "i_scale", "i_axis", "i_spin", "i_seed"),
            ])
            self.ast_meshes.append(mbuf)
            self.ast_inst.append(ibuf)
            self.ast_vaos.append(vao)
            self.ast_counts.append(len(mesh))

        # --- dust streaks (shares the hyperspace streak shader)
        self.dust_prog = gfx.program("hyperspace/streak.frag", vert="hyperspace/streak.vert")
        r = DUST_RADIUS * np.sqrt(self.rng.uniform(0.02, 1.0, MAX_DUST))
        a = self.rng.uniform(0, 2 * np.pi, MAX_DUST)
        dust = np.stack([r * np.cos(a), r * np.sin(a), self.rng.uniform(0, DUST_DEPTH, MAX_DUST),
                         self.rng.random(MAX_DUST) ** 2], axis=1).astype(np.float32)
        corners = np.array([0, -1, 1, -1, 0, 1, 1, 1], dtype=np.float32)
        self.dust_corner = ctx.buffer(corners.tobytes())
        self.dust_buf = ctx.buffer(dust.tobytes())
        self.dust_vao = ctx.vertex_array(self.dust_prog, [
            (self.dust_corner, "2f", "in_corner"),
            (self.dust_buf, "3f 1f/i", "in_pos", "in_seed"),
        ])

        # --- backdrop
        self.stars = StarfieldRenderer(gfx, generate_far_stars(6000, seed=31), None)
        self.backdrop = gfx.program("interplanetary/backdrop.frag")

        # --- motion state
        self.speed = 0.0
        self.travel = 0.0
        self.speed_boost = 0.0
        self.shake_env = 0.0
        self.punch = 0.0
        self.hue = 0.6
        self._prev_onset = 0.0
        self._burst_cooldown = 0.0
        self.view_rot = np.eye(3, dtype=np.float32)
        self._prepopulate()

    # ------------------------------------------------------------------
    def _random_xy(self, n: int) -> np.ndarray:
        xy = np.stack([self.rng.uniform(-FIELD_X, FIELD_X, n), self.rng.uniform(-FIELD_Y, FIELD_Y, n)], axis=1)
        # Keep a clear tube along the flight path
        return _push_out_of_tube(xy, 10.0, self.rng)

    def spawn_planet(self, z: float | None = None) -> Planet:
        kind = int(self.rng.choice(4, p=KIND_WEIGHTS))
        col_a, col_b, atmo, atmo_s = PLANET_LOOKS[kind][int(self.rng.integers(len(PLANET_LOOKS[kind])))]
        jitter = lambda c: tuple(float(np.clip(x * self.rng.uniform(0.85, 1.15), 0, 1)) for x in c)
        radius = float(self.rng.uniform(25, 60) if kind != 1 else self.rng.uniform(60, 140))
        ring = bool(self.rng.random() < (0.55 if kind == 1 else 0.15))
        # Alternate sides so consecutive planets don't overlap
        side = self._last_side + math.pi + self.rng.uniform(-1.0, 1.0)
        self._last_side = side
        extent = radius * (2.4 if ring else 1.25)
        offset = extent + float(self.rng.uniform(70, 260))
        pos = np.array([math.cos(side) * offset, math.sin(side) * offset * 0.6,
                        PLANET_SPAWN_Z if z is None else z], dtype=np.float64)
        tilt = self.rng.normal([0.0, 1.0, 0.0], [0.35, 0.0, 0.35])
        p = Planet(pos=pos, radius=radius, kind=kind, col_a=jitter(col_a), col_b=jitter(col_b),
                   atmo=atmo, atmo_strength=atmo_s, ring=ring, axis=tilt / np.linalg.norm(tilt),
                   spin_speed=float(self.rng.uniform(0.02, 0.08)), seed=float(self.rng.random()),
                   spin=float(self.rng.uniform(0, 6.28)))
        self.planets.append(p)
        self.planets_spawned += 1
        return p

    def _prepopulate(self) -> None:
        for z in (-500.0, -1700.0):
            self.spawn_planet(z)
        self.spawn_timer = self._next_spawn_interval()

    def _next_spawn_interval(self) -> float:
        return float(self.rng.uniform(18.0, 30.0)) / self.values["planet_freq"]

    def _burst(self, count: int = 25) -> None:
        """Throw a cluster of debris at the camera: re-use the farthest asteroids."""
        n_active = self._n_active()
        if n_active == 0:
            return
        idx = np.argsort(self.ast_pos[:n_active, 2])[:count]       # most negative z = farthest
        z = self.rng.uniform(-300.0, -120.0, len(idx))
        half = np.tan(np.radians(BASE_FOV / 2)) * np.abs(z)
        x = self.rng.uniform(-1.3, 1.3, len(idx)) * half
        y = self.rng.uniform(-0.8, 0.8, len(idx)) * half
        xy = _push_out_of_tube(np.stack([x, y], axis=1), 6.0, self.rng)
        self.ast_pos[idx, 0] = xy[:, 0]
        self.ast_pos[idx, 1] = xy[:, 1]
        self.ast_pos[idx, 2] = z

    def _n_active(self) -> int:
        return int(MAX_ASTEROIDS * self.values["debris"])

    # ------------------------------------------------------------------
    def on_update(self, dt: float) -> None:
        v = self.values
        self.speed_boost += (self.mod("speed") - self.speed_boost) * (1.0 - math.exp(-dt / 0.8))
        self.speed = CRUISE_SPEED * v["speed"] * (0.8 + self.speed_boost)
        step = self.speed * dt
        self.travel = (self.travel + step) % 1.0e6

        # Planets
        for p in self.planets:
            p.pos[2] += step
            p.spin += p.spin_speed * dt
        self.planets = [p for p in self.planets if p.pos[2] - p.extent < 60.0]
        self.spawn_timer -= dt * (0.8 + self.speed_boost) * v["speed"]
        if self.spawn_timer <= 0.0:
            if len(self.planets) < MAX_PLANETS:
                self.spawn_planet()
            self.spawn_timer = self._next_spawn_interval()

        # Asteroids: move, recycle the ones that passed the camera
        self.ast_pos[:, 2] += step
        passed = np.flatnonzero(self.ast_pos[:, 2] > 40.0)
        if passed.size:
            self.ast_pos[passed, 2] -= ASTEROID_FAR + self.rng.uniform(0, 200, passed.size)
            self.ast_pos[passed, :2] = self._random_xy(passed.size)

        # Onsets: FOV punch, shake kick and a debris burst
        onset = self.mod("punch")
        self._burst_cooldown -= dt
        if onset > 0.7 and self._prev_onset <= 0.7:
            self.shake_env = max(self.shake_env, onset)
            if self._burst_cooldown <= 0.0 and v["debris"] > 0.0:
                self._burst()
                self._burst_cooldown = 1.5
        self._prev_onset = onset
        self.punch += (onset - self.punch) * (1.0 - math.exp(-dt / (0.04 if onset > self.punch else 0.35)))
        self.shake_env = max(self.shake_env * math.exp(-dt / 0.3), self.mod("shake") * 0.6)
        self.hue += (0.55 + 0.35 * min(self.mod("hue"), 1.0) - self.hue) * (1.0 - math.exp(-dt / 2.0))

        # Camera shake: smooth multi-frequency wobble, scaled by the envelope
        amp = math.radians(0.5) * v["shake"] * self.shake_env
        t = self.time
        # Slow sway rather than a jolt
        yaw = amp * (math.sin(t * 5.0) * 0.6 + math.sin(t * 8.3 + 1.3) * 0.4)
        pitch = amp * (math.sin(t * 6.1 + 0.7) * 0.6 + math.sin(t * 9.7 + 2.1) * 0.4)
        rot = glm.rotate(glm.mat4(1.0), yaw, glm.vec3(0, 1, 0))
        rot = glm.rotate(rot, pitch, glm.vec3(1, 0, 0))
        self.view_rot = np.array(glm.transpose(glm.mat3(rot)).to_list(), dtype=np.float32).T

    def sun_world(self) -> np.ndarray:
        az = math.radians(self.values["sun_angle"])
        return np.array([math.sin(az) * math.cos(SUN_ELEVATION), math.sin(SUN_ELEVATION),
                         -math.cos(az) * math.cos(SUN_ELEVATION)], dtype=np.float32)

    # ------------------------------------------------------------------
    def render(self, fbo: moderngl.Framebuffer) -> None:
        ctx = self.ctx
        v = self.values
        w, h = fbo.size
        aspect = w / h
        fov = math.radians(BASE_FOV + 2.0 * min(self.punch, 1.5))
        proj = glm.perspective(fov, aspect, 0.5, 8000.0)
        R = self.view_rot
        view = glm.mat4(glm.mat3(*R.T.flatten().tolist()))
        sun_w = self.sun_world()
        sun_v = R @ sun_w

        # 1. backdrop: nebula + sun, then stars
        ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
        b = self.backdrop
        # view -> world is R^T; GLSL reads column-major, i.e. the rows of R
        b["u_inv_view"].write(np.ascontiguousarray(R, dtype="f4").tobytes())
        set_uniform(b, "u_time", self.time)
        set_uniform(b, "u_resolution", (w, h))
        set_uniform(b, "u_tan_half_fov", (math.tan(fov / 2) * aspect, math.tan(fov / 2)))
        set_uniform(b, "u_sun_world", tuple(sun_w))
        set_uniform(b, "u_sun_intensity", SUN_INTENSITY)
        set_uniform(b, "u_hue", self.hue)
        set_uniform(b, "u_nebula", 1.0 if v["nebula"] else 0.0)
        self.gfx.fullscreen(b)
        self.stars.render(StarUniforms(view=view, proj=proj, cam_pos=glm.vec3(0.0),
                                       resolution=(float(w), float(h)), time=self.time, brightness=0.8),
                          n_far=6000, n_local=0)

        # 2. planets, far to near, premultiplied alpha, depth from the ray hit
        ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        ctx.depth_func = "<="
        ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        p = self.planet_prog
        p["u_proj"].write(proj.to_bytes())
        set_uniform(p, "u_time", self.time)
        set_uniform(p, "u_sun", tuple(sun_v))
        set_uniform(p, "u_sun_intensity", SUN_INTENSITY)
        for pl in sorted(self.planets, key=lambda q: q.pos[2]):
            c = R @ pl.pos.astype(np.float32)
            if c[2] > pl.extent:          # fully behind the camera
                continue
            set_uniform(p, "u_center", tuple(c))
            set_uniform(p, "u_extent", pl.extent)
            set_uniform(p, "u_radius", pl.radius)
            set_uniform(p, "u_kind", pl.kind)
            set_uniform(p, "u_col_a", pl.col_a)
            set_uniform(p, "u_col_b", pl.col_b)
            set_uniform(p, "u_atmo", pl.atmo)
            set_uniform(p, "u_atmo_strength", pl.atmo_strength)
            set_uniform(p, "u_ring", 1.0 if pl.ring else 0.0)
            set_uniform(p, "u_axis", tuple(R @ pl.axis.astype(np.float32)))
            set_uniform(p, "u_spin", pl.spin)
            set_uniform(p, "u_seed", pl.seed)
            self.planet_vao.render(moderngl.TRIANGLE_STRIP, vertices=4)

        # 3. asteroids (opaque)
        ctx.disable(moderngl.BLEND)
        ctx.depth_func = "<"
        a = self.ast_prog
        a["u_proj"].write(proj.to_bytes())
        a["u_view"].write(view.to_bytes())
        set_uniform(a, "u_time", self.time)
        set_uniform(a, "u_sun", tuple(sun_v))
        set_uniform(a, "u_sun_intensity", SUN_INTENSITY)
        set_uniform(a, "u_fade_far", ASTEROID_FAR)
        n_active = self._n_active()
        if n_active:
            inst = np.concatenate([self.ast_pos, self.ast_scale[:, None], self.ast_axis,
                                   self.ast_spin[:, None], self.ast_seed[:, None]], axis=1)[:n_active]
            for k in range(ASTEROID_VARIANTS):
                part = np.ascontiguousarray(inst[k::ASTEROID_VARIANTS], dtype="f4")
                if len(part) == 0:
                    continue
                self.ast_inst[k].write(part.tobytes())
                self.ast_vaos[k].render(moderngl.TRIANGLES, vertices=self.ast_counts[k], instances=len(part))

        # 4. dust streaks: additive, depth-tested but not depth-writing
        fbo.depth_mask = False
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        d = self.dust_prog
        d["u_proj"].write((proj * view).to_bytes())
        sparkle = min(self.mod("sparkle"), 1.5)
        set_uniform(d, "u_resolution", (float(w), float(h)))
        set_uniform(d, "u_travel", self.travel)
        set_uniform(d, "u_depth", DUST_DEPTH)
        set_uniform(d, "u_length", min(self.speed * 0.004, 0.6))   # motes, not streaks
        set_uniform(d, "u_alpha", 0.05 + 0.1 * sparkle)
        set_uniform(d, "u_width", 0.8 * w / 1600.0)
        set_uniform(d, "u_tint", (1.0, 0.92, 0.8))
        n_dust = int(MAX_DUST * v["dust"])
        if n_dust:
            self.dust_vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=n_dust)
        fbo.depth_mask = True
        ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
        ctx.blend_func = moderngl.DEFAULT_BLENDING
        ctx.depth_func = "<"

    def release(self) -> None:
        self.stars.release()
        objs = [self.planet_vao, self.quad_buf, self.dust_vao, self.dust_buf, self.dust_corner,
                *self.ast_vaos, *self.ast_inst, *self.ast_meshes]
        for o in objs:
            o.release()
