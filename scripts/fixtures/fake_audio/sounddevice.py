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
_said = 0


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
