import moderngl
import pytest

from sound_space_visualizer.audio.analyzer import AudioFeatures
from sound_space_visualizer.render.gfx import Gfx
from sound_space_visualizer.render.post import HdrTarget
from sound_space_visualizer.scenes.blackhole import QUALITY, QUALITY_NAMES, BlackHoleScene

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
    return BlackHoleScene(Gfx(ctx))


def test_approach_closes_in_monotonically(scene):
    v = scene.values
    scene.set_value("loop", False)
    assert scene.distance() == pytest.approx(v["start_dist"])
    dists = []
    for t in range(0, int(scene.approach_duration) + 1, 10):
        scene.approach_t = float(t)
        dists.append(scene.distance())
    assert all(b < a for a, b in zip(dists, dists[1:]))
    # Within 5% of the remaining gap at the end of the approach time
    assert dists[-1] - v["end_dist"] < 0.05 * (v["start_dist"] - v["end_dist"]) + 1e-6


def test_loop_fades_out_and_restarts(scene):
    scene.set_value("approach_min", 1.0)
    end = scene.approach_duration + scene.HOLD_S
    scene.approach_t = end / 2
    assert scene.fade() == 1.0
    scene.approach_t = end - 0.5
    assert 0.0 < scene.fade() < 1.0
    scene.update(1.0, AudioFeatures())          # crosses the end
    assert scene.approach_t < 1.0               # restarted
    assert scene.fade() < 0.5                   # fading back in


def test_onset_sends_a_spiral_wave_outwards(scene):
    scene.update(DT, AudioFeatures())
    scene.update(DT, AudioFeatures(onset=1.0))
    scene.update(DT, AudioFeatures(onset=0.9))  # same event
    assert len(scene.waves) == 1
    r0 = scene.waves[0].radius
    for _ in range(60):
        scene.update(DT, AudioFeatures())
    assert scene.waves[0].radius > r0
    assert scene.wave_uniforms()[0][1] > 0.0
    for _ in range(60 * 10):
        scene.update(DT, AudioFeatures())
    assert scene.waves == []                    # expired past the outer disk edge


@pytest.mark.parametrize("name", QUALITY_NAMES)
def test_quality_sets_internal_resolution(ctx, scene, name):
    scene.set_value("quality", QUALITY_NAMES.index(name))
    out = HdrTarget(ctx, (400, 200), depth=False)
    scene.update(DT, AudioFeatures())
    scene.render(out.fbo)
    scale = QUALITY[name][1]
    assert scene.target.size == (int(400 * scale), int(200 * scale))
    out.release()
