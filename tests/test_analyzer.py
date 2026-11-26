import numpy as np
import pytest

from sound_space_visualizer.audio.analyzer import FFT_SIZE, AudioAnalyzer
from sound_space_visualizer.audio.sources import RingBuffer

SR = 48_000
HOP = 800  # 60 fps


def run(signal: np.ndarray, analyzer: AudioAnalyzer | None = None):
    analyzer = analyzer or AudioAnalyzer(SR)
    feats = []
    for end in range(HOP, signal.size + 1, HOP):
        feats.append(analyzer.process(signal[max(0, end - FFT_SIZE):end], HOP / SR))
    return feats


def sine(freq, amp, seconds):
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def noise_floor(seconds, db=-75.0, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(SR * seconds)) * 10 ** (db / 20)).astype(np.float32)


def click_train(interval, seconds, seed=1):
    sig = noise_floor(seconds, seed=seed)
    rng = np.random.default_rng(seed + 1)
    n_click = int(0.005 * SR)
    starts = np.arange(int(0.25 * SR), sig.size - n_click, int(interval * SR))
    for s in starts:
        sig[s:s + n_click] += rng.standard_normal(n_click).astype(np.float32) * 0.5
    return sig, len(starts)


def test_bass_tone_only_lights_bass():
    f = run(sine(60, 0.3, 2.0))[-1]
    assert f.bass > 0.7
    assert f.mid < 0.3
    assert f.treble < 0.3


def test_treble_tone_only_lights_treble():
    f = run(sine(8000, 0.3, 2.0))[-1]
    assert f.treble > 0.7
    assert f.bass < 0.3


def test_centroid_tracks_pitch():
    low = run(sine(150, 0.3, 2.0))[-1].centroid
    high = run(sine(6000, 0.3, 2.0))[-1].centroid
    assert low < 0.3 < 0.7 < high


def test_silence_below_gate_is_zero():
    feats = run(noise_floor(2.0, db=-90.0))
    f = feats[-1]
    assert f.level < 0.01 and f.bass < 0.01 and f.treble < 0.01
    assert all(x.onset == 0.0 for x in feats)
    assert f.spectrum.max() < 0.01


@pytest.mark.parametrize("amp", [0.01, 0.5])
def test_auto_gain_uses_full_range(amp):
    f = run(sine(440, amp, 3.0))[-1]
    assert f.level > 0.8


def test_one_onset_per_click():
    sig, n_clicks = click_train(0.5, 6.0)
    feats = run(sig)
    rising = sum(1 for a, b in zip(feats, feats[1:]) if b.onset > a.onset + 0.5)
    assert rising == n_clicks


def test_beat_tracking_finds_tempo():
    sig, _ = click_train(0.5, 8.0)  # 120 BPM
    f = run(sig)[-1]
    assert f.bpm == pytest.approx(120, abs=5)
    assert f.beat_confidence > 0.5


def test_ring_buffer_wraps_in_order():
    rb = RingBuffer(capacity=10)
    rb.write(np.arange(7, dtype=np.float32))
    rb.write(np.arange(7, 15, dtype=np.float32))
    np.testing.assert_array_equal(rb.read_latest(5), np.arange(10, 15))
    np.testing.assert_array_equal(rb.read_latest(10), np.arange(5, 15))
