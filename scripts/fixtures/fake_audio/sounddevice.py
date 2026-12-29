"""A pretend microphone and pair of speakers, so a whole conversation can be tested.

Put this folder first on PYTHONPATH and set NIMBUS_FAKE_AUDIO to a folder. Any 16 kHz
mono .wav dropped there as `say.wav` is "spoken" into the microphone; whatever Nimbus
says is written to `said-001.wav`, `said-002.wav` and so on. No real device is opened, so
it runs on a build server, and on a PC it neither listens to the room nor makes a sound.
"""

import os
import threading
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(os.environ["NIMBUS_FAKE_AUDIO"])
ECHO = float(os.environ.get("NIMBUS_FAKE_ECHO", "0"))    # how loudly the mic hears the speakers
DELAY_S = 0.334                                          # measured on a real Windows laptop
MIC_SR = 16_000
_said = 0
_room: list = []                 # (when it leaves the speakers, 16 kHz samples)


def _echo(start: float, n: int) -> np.ndarray:
    """What of our own voice the microphone hears in the n samples from `start`."""
    out = np.zeros(n, dtype=np.float32)
    for t, a in list(_room)[-400:]:
        i = round((t + DELAY_S - start) * MIC_SR)
        if -len(a) < i < n:
            lo, hi = max(i, 0), min(i + len(a), n)
            out[lo:hi] += a[lo - i:hi - i]
    return out * ECHO


def query_devices(device=None, kind=None):
    d = {"name": "Pretend device", "max_input_channels": 1, "max_output_channels": 2,
         "default_samplerate": 48000.0}
    return d if kind or device is not None else [d]


class RawInputStream:
    def __init__(self, samplerate, callback, blocksize=0, dtype="int16", channels=1, **_):
        self.sr, self.cb, self.raw = int(samplerate), callback, dtype == "int16"
        self.block = blocksize or self.sr // 50
        self._stop = threading.Event()

    def _run(self):
        queued = np.zeros(0, dtype=np.int16)
        due = time.perf_counter()
        while not self._stop.is_set():
            f = HERE / "say.wav"
            if not len(queued) and f.exists():
                with wave.open(str(f)) as w:
                    assert w.getframerate() == self.sr, "say.wav must match the microphone"
                    queued = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
                f.unlink()
            now, queued = queued[:self.block], queued[self.block:]
            now = np.pad(now, (0, self.block - len(now)))
            if ECHO:
                now = np.clip(now + _echo(due - self.block / self.sr, self.block) * 32767,
                              -32767, 32767).astype(np.int16)
            self.cb(now.tobytes() if self.raw else (now / 32768).astype(np.float32)[:, None],
                    self.block, None, None)
            due += self.block / self.sr
            time.sleep(max(0, due - time.perf_counter()))

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    def close(self):
        self._stop.set()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.close()


InputStream = RawInputStream


class OutputStream:
    """Speakers that take as long as the sound does, and go quiet at once on abort()."""

    AHEAD_S = 0.2

    def __init__(self, samplerate, **_):
        self.sr, self.next, self.all = int(samplerate), 0.0, []

    def start(self):
        self.next = time.perf_counter()

    def write(self, block):
        a = np.asarray(block, dtype=np.float32).ravel()
        self.all.append(a)
        self.next = max(self.next, time.perf_counter())
        n = round(len(a) * MIC_SR / self.sr)
        _room.append((self.next, np.interp(np.arange(n) * self.sr / MIC_SR, np.arange(len(a)), a)))
        self.next += len(a) / self.sr
        time.sleep(max(0.0, self.next - time.perf_counter() - self.AHEAD_S))

    def abort(self):
        now = time.perf_counter()
        _room[:] = [(t, a) for t, a in _room if t < now]

    def stop(self):
        time.sleep(max(0.0, self.next - time.perf_counter()))

    def close(self):
        if self.all:
            play(np.concatenate(self.all), self.sr)
        self.all = []


def play(audio, samplerate, **_):
    global _said
    _said += 1
    a = np.clip(np.asarray(audio, dtype=np.float32), -1, 1)
    part = HERE / "said.part"
    with wave.open(str(part), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(samplerate))
        w.writeframes((a * 32767).astype(np.int16).tobytes())
    part.replace(HERE / f"said-{_said:03}.wav")


def wait():
    pass


def stop():
    pass
