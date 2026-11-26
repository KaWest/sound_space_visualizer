"""Audio sources: microphone, WAV file playback, and silence.

Every source writes mono float32 samples into a RingBuffer from an audio-thread
callback. The render thread pulls the most recent window with `read_latest`.
Callbacks do nothing but copy, so the GIL is held as briefly as possible.
"""

from __future__ import annotations

import threading
import time
import wave
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

SAMPLE_RATE = 48_000
BLOCK_SIZE = 512


class RingBuffer:
    """Fixed-size circular buffer of float32 samples, safe for one writer and one reader."""

    def __init__(self, capacity: int = 8192):
        self._buf = np.zeros(capacity, dtype=np.float32)
        self._cap = capacity
        self._write = 0
        self._total = 0
        self._lock = threading.Lock()

    @property
    def total_written(self) -> int:
        return self._total

    def write(self, samples: np.ndarray) -> None:
        samples = np.asarray(samples, dtype=np.float32).ravel()
        n = samples.size
        if n == 0:
            return
        if n >= self._cap:
            samples = samples[-self._cap:]
            n = self._cap
        with self._lock:
            end = self._write + n
            if end <= self._cap:
                self._buf[self._write:end] = samples
            else:
                first = self._cap - self._write
                self._buf[self._write:] = samples[:first]
                self._buf[: n - first] = samples[first:]
            self._write = end % self._cap
            self._total += n

    def read_latest(self, n: int) -> np.ndarray:
        """Return the newest `n` samples in chronological order (zero-padded at start-up)."""
        n = min(n, self._cap)
        with self._lock:
            start = (self._write - n) % self._cap
            if start + n <= self._cap:
                out = self._buf[start:start + n].copy()
            else:
                first = self._cap - start
                out = np.concatenate((self._buf[start:], self._buf[: n - first]))
        return out


class AudioSource(ABC):
    sample_rate: int = SAMPLE_RATE

    def __init__(self) -> None:
        self.buffer = RingBuffer()
        self.error: str | None = None

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    def read_latest(self, n: int) -> np.ndarray:
        return self.buffer.read_latest(n)

    @property
    def suspect_no_permission(self) -> bool:
        return False


class SilentSource(AudioSource):
    """Fallback when no audio device can be opened."""

    def __init__(self, reason: str | None = None):
        super().__init__()
        self.error = reason

    @property
    def name(self) -> str:
        return "Silence"

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


def list_input_devices() -> list[tuple[int, str]]:
    import sounddevice as sd

    devices = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            devices.append((idx, dev["name"]))
    return devices


class MicSource(AudioSource):
    """Live microphone input via PortAudio."""

    def __init__(self, device: int | None = None):
        super().__init__()
        self.device = device
        self._stream = None
        self._device_name = "default"
        self._started_at = 0.0
        self._peak_seen = 0.0

    @property
    def name(self) -> str:
        return f"Mic: {self._device_name}"

    def start(self) -> None:
        import sounddevice as sd

        def callback(indata, frames, time_info, status):  # audio thread
            mono = indata[:, 0]
            self.buffer.write(mono)
            peak = float(np.abs(mono).max()) if frames else 0.0
            if peak > self._peak_seen:
                self._peak_seen = peak

        info = sd.query_devices(self.device, kind="input")
        self._device_name = info["name"]
        self.device = info["index"]  # resolve "default" to a concrete index
        self._stream = sd.InputStream(
            device=self.device,
            channels=1,
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            dtype="float32",
            latency="low",
            callback=callback,
        )
        self._stream.start()
        self._started_at = time.monotonic()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    @property
    def suspect_no_permission(self) -> bool:
        # macOS hands out an all-zero stream when microphone access is denied.
        # A real microphone always has some noise floor within a couple of seconds.
        return (
            self._stream is not None
            and time.monotonic() - self._started_at > 2.0
            and self._peak_seen == 0.0
        )


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Load a PCM WAV file as mono float32 in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        ints = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        ints = np.where(ints >= 1 << 23, ints - (1 << 24), ints)
        data = ints.astype(np.float32) / float(1 << 23)
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / float(1 << 31)
    else:
        raise ValueError(f"Unsupported sample width: {width} bytes")
    data = data.reshape(-1, n_channels).mean(axis=1)
    return data.astype(np.float32), rate


class WavFileSource(AudioSource):
    """Loops a WAV file. With `play=True` it is played through the speakers and the
    analyzer sees exactly the blocks being played, so picture and sound stay in sync.
    With `play=False` a background thread feeds blocks at real-time pace (headless)."""

    def __init__(self, path: str | Path, play: bool = True):
        super().__init__()
        self.path = Path(path)
        self.play = play
        self.data, self.sample_rate = load_wav(self.path)
        self._pos = 0
        self._stream = None
        self._thread: threading.Thread | None = None
        self._running = False

    @property
    def name(self) -> str:
        return f"File: {self.path.name}"

    def _next_block(self, frames: int) -> np.ndarray:
        out = np.empty(frames, dtype=np.float32)
        filled = 0
        while filled < frames:
            take = min(frames - filled, self.data.size - self._pos)
            out[filled:filled + take] = self.data[self._pos:self._pos + take]
            filled += take
            self._pos = (self._pos + take) % self.data.size
        return out

    def start(self) -> None:
        if self.play:
            import sounddevice as sd

            def callback(outdata, frames, time_info, status):
                block = self._next_block(frames)
                outdata[:, 0] = block
                self.buffer.write(block)

            self._stream = sd.OutputStream(
                channels=1,
                samplerate=self.sample_rate,
                blocksize=BLOCK_SIZE,
                dtype="float32",
                latency="low",
                callback=callback,
            )
            self._stream.start()
        else:
            self._running = True
            self._thread = threading.Thread(target=self._feed, daemon=True)
            self._thread.start()

    def _feed(self) -> None:
        period = BLOCK_SIZE / self.sample_rate
        next_t = time.monotonic()
        while self._running:
            self.buffer.write(self._next_block(BLOCK_SIZE))
            next_t += period
            time.sleep(max(0.0, next_t - time.monotonic()))

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
