from .audio_test import AudioTestScene
from .aurora import AuroraScene
from .blackhole import BlackHoleScene
from .hyperspace import HyperspaceScene
from .interplanetary import InterplanetaryScene
from .interstellar import InterstellarScene
from .base import BoolParam, ColorParam, EnumParam, FloatParam, ModTarget, Param, Scene

# Order defines hotkeys 1..5.
SCENE_CLASSES: list[type[Scene]] = [
    HyperspaceScene,
    AuroraScene,
    InterplanetaryScene,
    InterstellarScene,
    BlackHoleScene,
]
DEBUG_SCENES: list[type[Scene]] = [AudioTestScene]  # hotkey 0

__all__ = [
    "SCENE_CLASSES",
    "DEBUG_SCENES",
    "Scene",
    "Param",
    "FloatParam",
    "BoolParam",
    "ColorParam",
    "EnumParam",
    "ModTarget",
]
