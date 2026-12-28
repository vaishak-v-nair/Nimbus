"""The default voice is plain Kokoro George, needs no network, and reuses lines.

No network means no provider quota: speech cannot run out for the day.
Run:  uv run scripts/test_voice_default.py
"""
from __future__ import annotations

import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
for var in ("NIMBUS_VOICE", "NIMBUS_LANG", "NIMBUS_PERSONA", "SMOKE_TTS_VOICE"):
    os.environ.pop(var, None)

import yaml  # noqa: E402

from nimbus import speech as st  # noqa: E402
from nimbus.agent import load_persona  # noqa: E402
from nimbus_live import Mouth  # noqa: E402

GEORGE = "kokoro:bm_george"
results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


personas = yaml.safe_load((ROOT / "config/personas.yaml").read_text(encoding="utf-8"))
for key in personas["personas"]:
    check(load_persona(key)[1] == GEORGE, f"persona {key} speaks as George")
os.environ["NIMBUS_VOICE"] = "kokoro:bm_daniel"
check(load_persona()[1] == "kokoro:bm_daniel", "NIMBUS_VOICE overrides it")
del os.environ["NIMBUS_VOICE"]

if not (st.MODELS / "kokoro-v1.0.onnx").exists():
    print("SKIP rendering: models/kokoro-v1.0.onnx is not on this machine")
else:
    def refuse(*_a, **_k):
        raise OSError("network is cut for this test")

    socket.socket.connect = refuse
    socket.create_connection = refuse
    render, sr = st.load_voice(GEORGE)
    t = time.perf_counter()
    a = render("I'm here.")
    cold = (time.perf_counter() - t) * 1000
    check(sr == 24000 and len(a) > 4000 and np.abs(a).max() > 0.05,
          "George speaks with the network cut")
    keep = a.copy()
    a[:] = 0
    t = time.perf_counter()
    b = render("I'm here.")
    warm = (time.perf_counter() - t) * 1000
    check(np.array_equal(b, keep), "a repeated line is identical, whatever the caller did")
    check(warm < 20, f"and instant: {cold:.0f}ms, then {warm:.2f}ms")

    class Voice:
        said: list[str] = []
        STOCK = Mouth.STOCK

        def render(self, s):
            self.said.append(s)

    v = Voice()
    Mouth.warm(v)
    time.sleep(0.3)
    check(tuple(v.said) == Mouth.STOCK, "stock phrases are prepared in the background")

print(f"\n{sum(results)}/{len(results)} voice checks hold")
sys.exit(0 if all(results) else 1)
