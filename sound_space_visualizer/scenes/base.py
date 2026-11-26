"""Scene interface, parameter definitions and audio modulation mapping."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar

import moderngl

from ..audio.analyzer import AudioFeatures
from ..render.gfx import Gfx


# --- Parameters: the UI panel builds widgets from these automatically ----------
@dataclass
class Param:
    key: str
    label: str
    default: Any
    tooltip: str = ""
    on_change: Callable[["Scene", Any], None] | None = field(default=None, repr=False)


@dataclass
class FloatParam(Param):
    min: float = 0.0
    max: float = 1.0
    fmt: str = "%.2f"


@dataclass
class BoolParam(Param):
    pass


@dataclass
class ColorParam(Param):
    pass  # default is an (r, g, b) tuple in 0..1


@dataclass
class EnumParam(Param):
    options: tuple[str, ...] = ()  # default is an index into options


# --- Modulation: named targets mapped to an audio feature ---------------------
@dataclass
class ModTarget:
    source: str          # one of audio.analyzer.SOURCES
    amount: float = 1.0
    curve: float = 1.0   # exponent: >1 = only strong signals count, <1 = more sensitive
    label: str = ""


REACTIVITY = FloatParam("reactivity", "Audio reactivity", 1.0, "How strongly sound drives the scene", min=0.0, max=2.0)


class Scene(ABC):
    name: ClassVar[str] = "Scene"
    params: ClassVar[list[Param]] = []
    mods: ClassVar[dict[str, ModTarget]] = {}
    status: str | None = None  # optional one-line state shown in the panel

    def __init__(self, gfx: Gfx):
        self.gfx = gfx
        self.ctx: moderngl.Context = gfx.ctx
        self.values: dict[str, Any] = {p.key: p.default for p in self.all_params()}
        self.mod_map: dict[str, ModTarget] = {k: ModTarget(**vars(m)) for k, m in self.mods.items()}
        self.audio = AudioFeatures()
        self.time = 0.0

    @classmethod
    def all_params(cls) -> list[Param]:
        return [*cls.params, REACTIVITY]

    def set_value(self, key: str, value: Any) -> None:
        self.values[key] = value
        for p in self.all_params():
            if p.key == key and p.on_change is not None:
                p.on_change(self, value)

    def mod(self, key: str) -> float:
        m = self.mod_map[key]
        v = max(self.audio.get(m.source), 0.0)
        return m.amount * (v ** m.curve) * self.values["reactivity"]

    def update(self, dt: float, audio: AudioFeatures) -> None:
        self.audio = audio
        self.time += dt
        self.on_update(dt)

    def on_update(self, dt: float) -> None:
        pass

    def on_key(self, key: int, keys) -> bool:
        """Scene-specific hotkeys. Return True if the key was handled."""
        return False

    @abstractmethod
    def render(self, fbo: moderngl.Framebuffer) -> None: ...

    def release(self) -> None:
        pass
