"""Headless render smoke test: every scene compiles, renders, and is not all black."""

import moderngl
import numpy as np
import pytest

from sound_space_visualizer.audio.analyzer import N_BANDS, AudioFeatures
from sound_space_visualizer.render.gfx import Gfx
from sound_space_visualizer.render.post import PostProcessor, RenderSettings
from sound_space_visualizer.scenes import DEBUG_SCENES, SCENE_CLASSES
from sound_space_visualizer.scenes.manager import SceneManager

SIZE = (320, 180)


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:  # no GPU / display in CI
        pytest.skip(f"no OpenGL context: {e}")
    yield c
    c.release()


def loud_audio():
    return AudioFeatures(level=0.8, bass=0.9, mid=0.6, treble=0.5, onset=1.0, centroid=0.5,
                         spectrum=np.linspace(1, 0.2, N_BANDS, dtype=np.float32))


@pytest.mark.parametrize("scene_cls", SCENE_CLASSES + DEBUG_SCENES, ids=lambda c: c.name)
def test_scene_renders(ctx, scene_cls):
    gfx = Gfx(ctx)
    settings = RenderSettings()
    post = PostProcessor(gfx, SIZE)
    scene = scene_cls(gfx)
    mgr = SceneManager([scene], post, settings)
    out_tex = ctx.texture(SIZE, 4)
    out = ctx.framebuffer([out_tex])
    audio = loud_audio()
    gfx.update_audio(audio)
    for _ in range(3):
        mgr.update(1 / 60, audio)
    mix = mgr.render()
    post.apply(out, (0, 0, *SIZE), mix, 1.0, settings)
    img = np.frombuffer(out.read(components=3), dtype=np.uint8)
    assert img.mean() > 2.0, "frame is black"
    assert np.isfinite(img).all()


def test_crossfade_reaches_target(ctx):
    gfx = Gfx(ctx)
    settings = RenderSettings(crossfade_seconds=0.5)
    post = PostProcessor(gfx, SIZE)
    scenes = [cls(gfx) for cls in SCENE_CLASSES[:2]]
    mgr = SceneManager(scenes, post, settings)
    mgr.switch(1)
    assert mgr.transitioning
    mgr.update(0.25, AudioFeatures())
    assert 0.0 < mgr.render() < 1.0
    mgr.update(0.3, AudioFeatures())
    assert not mgr.transitioning and mgr.active == 1


def test_interstellar_onset_flares_a_visible_star(ctx):
    from sound_space_visualizer.scenes.interstellar import InterstellarScene

    scene = InterstellarScene(Gfx(ctx))
    scene.update(1 / 60, AudioFeatures())
    scene.update(1 / 60, AudioFeatures(onset=1.0))
    assert len(scene.flares) == 1
    # Held onset is one event, not one per frame
    scene.update(1 / 60, AudioFeatures(onset=0.9))
    assert len(scene.flares) == 1


def test_interstellar_relativistic_beta_eases_in(ctx):
    from sound_space_visualizer.scenes.interstellar import InterstellarScene

    scene = InterstellarScene(Gfx(ctx))
    scene.set_value("relativistic", True)
    scene.update(0.1, AudioFeatures())
    assert 0.0 < scene.beta < scene.values["beta"]
    for _ in range(100):
        scene.update(0.1, AudioFeatures())
    assert scene.beta == pytest.approx(scene.values["beta"], abs=1e-3)
