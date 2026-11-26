import moderngl
import numpy as np
import pytest

from sound_space_visualizer.audio.analyzer import AudioFeatures
from sound_space_visualizer.render.gfx import Gfx
from sound_space_visualizer.render.post import HdrTarget
from sound_space_visualizer.scenes.aurora import PRESET_NAMES, PRESETS, AuroraScene


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:
        pytest.skip(f"no OpenGL context: {e}")
    yield c
    c.release()


@pytest.fixture
def scene(ctx):
    return AuroraScene(Gfx(ctx))


def test_preset_sets_all_three_colours(scene):
    idx = PRESET_NAMES.index("Red storm")
    scene.set_value("preset", idx)
    assert (scene.values["col_low"], scene.values["col_mid"], scene.values["col_high"]) == PRESETS["Red storm"]


def test_onset_spawns_one_travelling_surge(scene):
    scene.update(1 / 60, AudioFeatures())
    scene.update(1 / 60, AudioFeatures(onset=1.0))
    scene.update(1 / 60, AudioFeatures(onset=0.95))  # same event, still high
    assert len(scene.surges) == 1
    x0 = scene.surges[0].x
    for _ in range(30):
        scene.update(1 / 60, AudioFeatures())
    assert scene.surges[0].x != x0
    assert scene.surge_uniforms()[0][1] > 0.0


def mean_brightness(ctx, scene, intensity):
    scene.set_value("intensity", intensity)
    target = HdrTarget(ctx, (240, 135), depth=False)
    target.fbo.use()
    target.fbo.clear()
    scene.update(1 / 60, AudioFeatures())
    scene.render(target.fbo)
    img = np.frombuffer(target.fbo.read(components=3, dtype="f2"), dtype=np.float16).astype(np.float32)
    target.release()
    return float(img.mean())


def test_intensity_controls_brightness(ctx, scene):
    off = mean_brightness(ctx, scene, 0.0)
    mid = mean_brightness(ctx, scene, 1.0)
    storm = mean_brightness(ctx, scene, 2.0)
    assert off < mid < storm
    assert mid > off * 1.5  # the aurora clearly brightens the night sky
