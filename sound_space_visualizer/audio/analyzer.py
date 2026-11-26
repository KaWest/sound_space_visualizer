"""Turns raw audio frames into smooth, normalized features for the visuals.

Runs once per rendered frame on the render thread:
    samples (latest 2048) -> Hann window -> rFFT -> 32 log bands
    -> level / bass / mid / treble / centroid / flux
    -> onset detection (adaptive threshold) + optional beat phase
    -> auto-gain, noise gate, asymmetric envelope smoothing
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

FFT_SIZE = 2048
N_BANDS = 32
F_MIN, F_MAX = 30.0, 16_000.0
BASS_RANGE = (30.0, 250.0)
MID_RANGE = (250.0, 4_000.0)
TREBLE_RANGE = (4_000.0, 16_000.0)
EPS = 1e-12


@dataclass(frozen=True)
class AudioFeatures:
    """Everything a scene may use. Scalars are 0..1 (roughly; transients may overshoot)."""

    level: float = 0.0
    bass: float = 0.0
    mid: float = 0.0
    treble: float = 0.0
    flux: float = 0.0
    onset: float = 0.0          # impulse: jumps to ~1 on a transient, decays to 0
    centroid: float = 0.0       # 0 = dark/low, 1 = bright/high
    beat_phase: float = 0.0     # 0..1 sawtooth locked to detected tempo
    beat_confidence: float = 0.0
    bpm: float = 0.0
    level_db: float = -120.0    # raw RMS in dBFS, before gain
    spectrum: np.ndarray = field(default_factory=lambda: np.zeros(N_BANDS, dtype=np.float32))

    def get(self, name: str) -> float:
        return float(getattr(self, name))


SOURCES = ("level", "bass", "mid", "treble", "flux", "onset", "centroid", "beat_phase")


class Envelope:
    """Asymmetric one-pole smoother: fast attack, slow release."""

    def __init__(self, attack: float, release: float):
        self.attack = attack
        self.release = release
        self.value = 0.0

    def __call__(self, x: float, dt: float) -> float:
        tau = self.attack if x > self.value else self.release
        self.value += (x - self.value) * (1.0 - np.exp(-dt / max(tau, 1e-4)))
        return self.value


class AutoGain:
    """Tracks a slowly decaying running peak so output uses the 0..1 range in any room."""

    def __init__(self, half_life: float = 6.0, floor: float = 1e-4):
        self.half_life = half_life
        self.floor = floor
        self.peak = floor

    def __call__(self, x: float, dt: float) -> float:
        decay = 0.5 ** (dt / self.half_life)
        self.peak = max(x, self.peak * decay, self.floor)
        return x / self.peak


def _band_bin_ranges(sample_rate: int, n_fft: int) -> list[tuple[int, int]]:
    """Bin index ranges [lo, hi) for N_BANDS log-spaced bands. Every band gets >= 1 bin."""
    edges = np.geomspace(F_MIN, F_MAX, N_BANDS + 1)
    bin_hz = sample_rate / n_fft
    ranges = []
    prev_hi = 1
    for lo_f, hi_f in zip(edges[:-1], edges[1:]):
        lo = max(int(np.floor(lo_f / bin_hz)), prev_hi)
        hi = max(int(np.ceil(hi_f / bin_hz)), lo + 1)
        ranges.append((lo, hi))
        prev_hi = hi
    return ranges


class AudioAnalyzer:
    def __init__(self, sample_rate: int = 48_000):
        self.sample_rate = sample_rate
        self.window = np.hanning(FFT_SIZE).astype(np.float32)
        # Normalize so a full-scale sine gives magnitude ~1.
        self._win_norm = 2.0 / self.window.sum()
        freqs = np.fft.rfftfreq(FFT_SIZE, 1.0 / sample_rate)
        self.freqs = freqs
        self.band_ranges = _band_bin_ranges(sample_rate, FFT_SIZE)
        self._masks = {
            name: (freqs >= lo) & (freqs < hi)
            for name, (lo, hi) in (("bass", BASS_RANGE), ("mid", MID_RANGE), ("treble", TREBLE_RANGE))
        }
        self._centroid_mask = (freqs >= 40.0) & (freqs < 16_000.0)

        # User-tunable
        self.sensitivity = 1.0
        self.gate_db = -60.0

        self._gain = {k: AutoGain() for k in ("level", "bass", "mid", "treble")}
        self._env = {
            "level": Envelope(0.010, 0.250),
            "bass": Envelope(0.010, 0.200),
            "mid": Envelope(0.015, 0.250),
            "treble": Envelope(0.005, 0.150),
            "centroid": Envelope(0.100, 0.400),
            "flux": Envelope(0.005, 0.100),
        }
        self._spec_env = np.zeros(N_BANDS, dtype=np.float32)
        self._spec_peak_db = -60.0
        self._prev_spec = np.zeros(N_BANDS, dtype=np.float32)

        # Onset state
        self.onset_k = 1.6               # threshold = median + k * MAD
        self.onset_min_interval = 0.10   # seconds
        self._flux_hist: deque[tuple[float, float]] = deque()
        self._time = 0.0
        self._last_onset = -10.0
        self._onset = 0.0
        self._flux_gain = AutoGain(half_life=8.0, floor=1e-3)

        # Beat tracking state
        self._onset_times: deque[float] = deque(maxlen=16)
        self._period = 0.0
        self._phase = 0.0
        self._beat_conf = 0.0

    # ------------------------------------------------------------------
    def process(self, samples: np.ndarray, dt: float) -> AudioFeatures:
        dt = float(np.clip(dt, 1e-4, 0.25))
        self._time += dt
        x = np.asarray(samples, dtype=np.float32)
        if x.size < FFT_SIZE:
            x = np.pad(x, (FFT_SIZE - x.size, 0))
        x = x[-FFT_SIZE:]

        rms = float(np.sqrt(np.mean(x * x) + EPS))
        level_db = 20.0 * np.log10(rms + EPS)
        # Soft noise gate: 0 below gate, 1 at gate + 6 dB.
        g = np.clip((level_db - self.gate_db) / 6.0, 0.0, 1.0)
        gate = g * g * (3.0 - 2.0 * g)

        mag = np.abs(np.fft.rfft(x * self.window)) * self._win_norm
        power = mag * mag

        # --- band amplitudes (sqrt of summed power) --------------------------
        raw = {
            name: float(np.sqrt(power[mask].sum() + EPS))
            for name, mask in self._masks.items()
        }
        raw["level"] = rms

        out: dict[str, float] = {}
        if gate > 0.0:
            for name in ("level", "bass", "mid", "treble"):
                self._gain[name](raw[name], dt)
        # Bands share part of their reference: a band never gets more than 4x gain
        # relative to the loudest band, so a pure bass tone does not light up treble.
        band_ref = 0.25 * max(self._gain[n].peak for n in ("bass", "mid", "treble"))
        for name in ("level", "bass", "mid", "treble"):
            ref = self._gain[name].peak if name == "level" else max(self._gain[name].peak, band_ref)
            norm = raw[name] / ref if gate > 0.0 else 0.0
            val = np.clip(norm * self.sensitivity * gate, 0.0, 1.5)
            out[name] = self._env[name](float(val), dt)

        # --- centroid on a log-frequency scale, 100 Hz -> 0, 8 kHz -> 1 ------
        p = power[self._centroid_mask]
        f = self.freqs[self._centroid_mask]
        c_hz = float((f * p).sum() / (p.sum() + EPS))
        c_norm = np.clip(np.log(max(c_hz, 1.0) / 100.0) / np.log(80.0), 0.0, 1.0)
        out["centroid"] = self._env["centroid"](float(c_norm) if gate > 0.5 else self._env["centroid"].value, dt)

        # --- 32-band spectrum, normalized against a running global peak ------
        band_pow = np.array([power[lo:hi].sum() for lo, hi in self.band_ranges], dtype=np.float32)
        band_db = 10.0 * np.log10(band_pow + EPS)
        decay_db = 6.0 * dt / 6.0  # peak falls ~1 dB/s
        self._spec_peak_db = max(float(band_db.max()), self._spec_peak_db - decay_db, -60.0)
        dyn_range = 50.0
        spec = np.clip((band_db - (self._spec_peak_db - dyn_range)) / dyn_range, 0.0, 1.0)
        spec = spec * gate * min(self.sensitivity, 2.0)
        spec = np.clip(spec, 0.0, 1.0).astype(np.float32)

        # --- spectral flux on the normalized (log) spectrum ------------------
        flux = float(np.maximum(spec - self._prev_spec, 0.0).sum())
        self._prev_spec = spec
        rel = 1.0 - np.exp(-dt / 0.12)
        attack = 1.0 - np.exp(-dt / 0.01)
        self._spec_env += (spec - self._spec_env) * np.where(spec > self._spec_env, attack, rel)

        onset_now = self._detect_onset(flux, gate)
        flux_norm = np.clip(self._flux_gain(flux, dt), 0.0, 1.0)
        out["flux"] = self._env["flux"](float(flux_norm), dt)

        # Onset impulse decays exponentially (tau 150 ms).
        self._onset *= np.exp(-dt / 0.15)
        if onset_now:
            self._onset = 1.0
            self._register_beat(self._time)
        self._advance_phase(dt)

        return AudioFeatures(
            level=out["level"],
            bass=out["bass"],
            mid=out["mid"],
            treble=out["treble"],
            flux=out["flux"],
            onset=float(self._onset),
            centroid=out["centroid"],
            beat_phase=float(self._phase),
            beat_confidence=float(self._beat_conf),
            bpm=60.0 / self._period if self._period > 0 else 0.0,
            level_db=float(level_db),
            spectrum=self._spec_env.copy(),
        )

    # ------------------------------------------------------------------
    def _detect_onset(self, flux: float, gate: float) -> bool:
        hist = self._flux_hist
        hist.append((self._time, flux))
        while hist and self._time - hist[0][0] > 1.0:
            hist.popleft()
        if len(hist) < 5 or gate < 0.5:
            return False
        vals = np.fromiter((v for _, v in hist), dtype=np.float32)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        threshold = med + self.onset_k * mad + 0.35
        if flux > threshold and self._time - self._last_onset >= self.onset_min_interval:
            self._last_onset = self._time
            return True
        return False

    def _register_beat(self, t: float) -> None:
        self._onset_times.append(t)
        if len(self._onset_times) < 4:
            return
        iois = np.diff(np.asarray(self._onset_times))
        # Fold intervals into 0.3..1.0 s (60..200 BPM) by halving/doubling.
        folded = []
        for ioi in iois:
            while ioi < 0.3:
                ioi *= 2.0
            while ioi > 1.0:
                ioi /= 2.0
            folded.append(ioi)
        folded = np.asarray(folded)
        period = float(np.median(folded))
        spread = float(np.median(np.abs(folded - period))) / period
        self._beat_conf = float(np.clip(1.0 - spread * 8.0, 0.0, 1.0))
        if self._beat_conf > 0.3:
            self._period = period if self._period == 0 else 0.7 * self._period + 0.3 * period
            # Nudge phase towards 0 at the onset (phase-locking).
            err = self._phase if self._phase < 0.5 else self._phase - 1.0
            self._phase = (self._phase - 0.5 * err) % 1.0

    def _advance_phase(self, dt: float) -> None:
        if self._period > 0:
            self._phase = (self._phase + dt / self._period) % 1.0
        # Confidence fades if no onsets arrive for a while.
        if self._time - self._last_onset > 3.0:
            self._beat_conf *= np.exp(-dt / 2.0)
