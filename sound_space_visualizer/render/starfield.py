"""Shared star catalogue and instanced star renderer.

Two layers:
  * far stars: directions on the sky sphere (at infinity, no parallax), with a
    realistic magnitude distribution (each fainter magnitude ~3x more numerous).
  * local stars: points in a box that wraps around the camera, giving true 3D
    parallax for infinite travel. Flux falls off with 1/d^2.

Each star is an instanced screen-aligned quad (not GL points, whose max size is
driver-dependent), drawn additively into the HDR target.
"""

from __future__ import annotations

from dataclasses import dataclass

from pyglm import glm
import moderngl
import numpy as np

from .gfx import Gfx, set_uniform

# Per-instance layout: position xyz + is_local flag, flux, temperature (K), seed
STAR_FORMAT = "4f 1f 1f 1f/i"
STAR_ATTRS = ("in_pos", "in_flux", "in_temp", "in_seed")


def _sample_temperatures(rng: np.random.Generator, n: int) -> np.ndarray:
    """Rough mix of stellar classes as seen in a naked-eye sky (K/M through B)."""
    edges = np.array([[2800, 4200], [4200, 6000], [6000, 9000], [9000, 14000], [14000, 30000]])
    weights = np.array([0.30, 0.35, 0.22, 0.09, 0.04])
    cls = rng.choice(len(weights), size=n, p=weights)
    lo, hi = edges[cls, 0], edges[cls, 1]
    return (lo + rng.random(n) * (hi - lo)).astype(np.float32)


def _random_directions(rng: np.random.Generator, n: int) -> np.ndarray:
    v = rng.standard_normal((n, 3))
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def generate_far_stars(n: int, seed: int = 1, m_min: float = -1.0, m_max: float = 7.5) -> np.ndarray:
    """Stars at infinity. Magnitudes follow N(<m) ~ 10^(0.5 m); flux 1.0 == magnitude 0."""
    rng = np.random.default_rng(seed)
    a, b = 10 ** (0.5 * m_min), 10 ** (0.5 * m_max)
    m = np.log10(a + rng.random(n) * (b - a)) / 0.5
    flux = 10 ** (-0.4 * m)
    data = np.zeros((n, 7), dtype=np.float32)
    data[:, :3] = _random_directions(rng, n)
    data[:, 3] = 0.0
    data[:, 4] = flux
    data[:, 5] = _sample_temperatures(rng, n)
    data[:, 6] = rng.random(n)
    # Brightest first: a lower star count keeps the bright stars.
    return data[np.argsort(-flux)]


def generate_local_stars(n: int, box: float, seed: int = 2) -> np.ndarray:
    """Stars in a wrapping box. Luminosity from a Pareto (power-law) distribution."""
    rng = np.random.default_rng(seed)
    lum = np.minimum((1.0 - rng.random(n)) ** (-1.0 / 1.4), 60.0) * 0.6
    data = np.zeros((n, 7), dtype=np.float32)
    data[:, :3] = (rng.random((n, 3)) - 0.5) * box
    data[:, 3] = 1.0
    data[:, 4] = lum
    data[:, 5] = _sample_temperatures(rng, n)
    data[:, 6] = rng.random(n)
    return data[rng.permutation(n)]


@dataclass
class StarUniforms:
    view: glm.mat4            # camera rotation only (world -> view)
    proj: glm.mat4
    cam_pos: glm.vec3
    resolution: tuple[float, float]
    time: float
    brightness: float = 1.0
    twinkle: float = 0.0
    beta: float = 0.0         # relativistic speed (fraction of c) along view -Z
    flare_ids: tuple[float, ...] = (-1.0, -1.0, -1.0, -1.0)
    flare_amounts: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)


class StarfieldRenderer:
    def __init__(self, gfx: Gfx, far: np.ndarray, local: np.ndarray | None, box: float = 120.0):
        self.gfx = gfx
        ctx = gfx.ctx
        self.box = box
        self.far = far
        self.local = local
        self.prog = gfx.program("stars/star.frag", vert="stars/star.vert")
        corners = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32)
        self.quad = ctx.buffer(corners.tobytes())
        self.far_buf = ctx.buffer(far.tobytes())
        self.far_vao = ctx.vertex_array(
            self.prog, [(self.quad, "2f", "in_corner"), (self.far_buf, STAR_FORMAT, *STAR_ATTRS)])
        self.local_vao = None
        if local is not None and len(local):
            self.local_buf = ctx.buffer(local.tobytes())
            self.local_vao = ctx.vertex_array(
                self.prog, [(self.quad, "2f", "in_corner"), (self.local_buf, STAR_FORMAT, *STAR_ATTRS)])

    def render(self, u: StarUniforms, n_far: int, n_local: int) -> None:
        ctx = self.gfx.ctx
        p = self.prog
        p["u_view"].write(u.view.to_bytes())
        p["u_proj"].write(u.proj.to_bytes())
        set_uniform(p, "u_cam", tuple(u.cam_pos))
        set_uniform(p, "u_box", self.box)
        set_uniform(p, "u_resolution", u.resolution)
        set_uniform(p, "u_time", u.time)
        set_uniform(p, "u_brightness", u.brightness)
        set_uniform(p, "u_twinkle", u.twinkle)
        set_uniform(p, "u_beta", u.beta)
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        set_uniform(p, "u_flare_ids", u.flare_ids)
        set_uniform(p, "u_flare_amounts", u.flare_amounts)
        self.far_vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=min(n_far, len(self.far)))
        if self.local_vao is not None and n_local > 0:
            set_uniform(p, "u_flare_amounts", (0.0, 0.0, 0.0, 0.0))
            self.local_vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=min(n_local, len(self.local)))
        ctx.disable(moderngl.BLEND)
        ctx.blend_func = moderngl.DEFAULT_BLENDING

    def release(self) -> None:
        for obj in (self.far_vao, self.local_vao, self.quad, self.far_buf, getattr(self, "local_buf", None)):
            if obj is not None:
                obj.release()
