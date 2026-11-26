"""Shared GPU helpers: shader loading with #include, fullscreen passes, audio texture."""

from __future__ import annotations

import re
from pathlib import Path

import moderngl
import numpy as np

from ..audio.analyzer import N_BANDS, AudioFeatures

SHADER_DIR = Path(__file__).parent / "shaders"
SPECTRUM_UNIT = 15
_INCLUDE_RE = re.compile(r'^\s*#include\s+"([^"]+)"\s*$', re.MULTILINE)


def load_shader_source(name: str, defines: dict[str, object] | None = None) -> str:
    seen: set[str] = set()

    def expand(rel: str) -> str:
        if rel in seen:  # include guard
            return ""
        seen.add(rel)
        text = (SHADER_DIR / rel).read_text()
        return _INCLUDE_RE.sub(lambda m: expand(m.group(1)), text)

    src = expand(name)
    if defines:
        lines = src.split("\n", 1)  # keep #version first
        block = "\n".join(f"#define {k} {v}" for k, v in defines.items())
        src = f"{lines[0]}\n{block}\n{lines[1] if len(lines) > 1 else ''}"
    return src


def set_uniform(prog: moderngl.Program, name: str, value) -> None:
    """Set a uniform if the compiler kept it (unused uniforms are optimized away)."""
    u = prog.get(name, None)
    if u is not None:
        u.value = value


class Gfx:
    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self._vaos: dict[int, moderngl.VertexArray] = {}
        self.spectrum_tex = ctx.texture((N_BANDS, 1), 1, dtype="f4")
        self.spectrum_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.spectrum_tex.repeat_x = False
        self.spectrum_tex.repeat_y = False

    def program(self, frag: str, vert: str = "fullscreen.vert",
                defines: dict[str, object] | None = None) -> moderngl.Program:
        prog = self.ctx.program(
            vertex_shader=load_shader_source(vert, defines),
            fragment_shader=load_shader_source(frag, defines),
        )
        set_uniform(prog, "u_spectrum", SPECTRUM_UNIT)
        return prog

    def fullscreen(self, prog: moderngl.Program) -> None:
        vao = self._vaos.get(id(prog))
        if vao is None:
            vao = self.ctx.vertex_array(prog, [])
            self._vaos[id(prog)] = vao
        vao.render(moderngl.TRIANGLES, vertices=3)

    def update_audio(self, audio: AudioFeatures) -> None:
        self.spectrum_tex.write(np.ascontiguousarray(audio.spectrum, dtype="f4").tobytes())
        self.spectrum_tex.use(SPECTRUM_UNIT)
