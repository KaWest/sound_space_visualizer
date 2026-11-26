import moderngl
import numpy as np
import pytest

from sound_space_visualizer.audio.analyzer import AudioFeatures
from sound_space_visualizer.render.gfx import Gfx
from sound_space_visualizer.scenes.interplanetary import ASTEROID_FAR, MAX_PLANETS, InterplanetaryScene

DT = 1 / 60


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
    return InterplanetaryScene(Gfx(ctx))


def test_asteroids_recycle_ahead_of_camera(scene):
    for _ in range(600):  # 10 s of travel
        scene.update(DT, AudioFeatures())
    z = scene.ast_pos[:, 2]
    assert (z <= 40.0 + scene.speed * DT).all()
    assert (z >= -ASTEROID_FAR - 200.0).all()
    # Nothing sits in the clear tube along the flight path
    assert (np.linalg.norm(scene.ast_pos[:, :2], axis=1) >= 9.9).all()


def test_planets_keep_coming_and_never_overflow(scene):
    start = scene.planets_spawned
    music = AudioFeatures(level=0.5, bass=0.4)
    for _ in range(60 * 90):  # 90 s of music
        scene.update(DT, music)
        assert len(scene.planets) <= MAX_PLANETS
    assert scene.planets_spawned - start >= 3  # a new planet every ~20-25 s with music
    for p in scene.planets:
        # Never on a collision course: the flight path clears the planet's rings/atmosphere
        assert np.hypot(p.pos[0], p.pos[1] / 0.6) > p.extent


def test_onset_throws_a_debris_burst_into_view(scene):
    scene.update(DT, AudioFeatures())
    before = np.sum((scene.ast_pos[:, 2] > -400) & (scene.ast_pos[:, 2] < -150))
    scene.update(DT, AudioFeatures(onset=1.0))
    after = np.sum((scene.ast_pos[:, 2] > -400) & (scene.ast_pos[:, 2] < -150))
    assert after >= before + 15
    # Cooldown: a second onset right away does not burst again
    scene.update(DT, AudioFeatures())
    scene.update(DT, AudioFeatures(onset=1.0))
    assert scene._burst_cooldown > 1.0


def test_level_raises_speed(scene):
    for _ in range(120):
        scene.update(DT, AudioFeatures(level=0.0))
    quiet = scene.speed
    for _ in range(240):
        scene.update(DT, AudioFeatures(level=1.0))
    assert quiet * 1.4 < scene.speed < quiet * 2.5   # noticeably faster, but still a calm cruise
    assert quiet > 0.0  # never stops
