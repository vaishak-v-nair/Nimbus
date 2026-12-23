"""The NOCA bridge, offline: a pretend sandbox process, the real gate.

  HONEST    "done" only when NOCA says completed AND gives a conclusion
  PRIVATE   the key and the job travel by stdin, never on a command line
  GATED     nothing starts without the spoken phrase
  FREE      the setup script and the bridge name the same model, and it is a free one

Run:  uv run scripts/test_noca.py
      uv run scripts/test_noca.py --live "<job>"   the real sandbox
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("NIMBUS_TRACE", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nimbus import noca  # noqa: E402
from nimbus.tools import registry  # noqa: E402
from nimbus.tools import hands as pack  # noqa: E402
from nimbus.tools.safety import ConfirmationRequired, Executor  # noqa: E402

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


class Pipe(io.BytesIO):
    def close(self):
        self.sent = self.getvalue()


class Proc:
    """Stands in for wsl.exe."""

    calls: list[list[str]] = []
    lines: list = []
    hold = threading.Event()

    def __init__(self, argv, **kw):
        Proc.calls.append(argv)
        self.argv, self.stdin, Proc.last = argv, Pipe(), self
        if "stop" in argv:
            Proc.hold.set()

    @property
    def stdout(self):
        for x in Proc.lines:
            if x is None:
                Proc.hold.wait(5)
            else:
                yield (x if isinstance(x, bytes) else json.dumps(x).encode()) + b"\n"

    def wait(self, t=None):
        return 0

    def poll(self):
        return 0

    def kill(self):
        pass


def job(*lines, stop=False, goal="look something up"):
    Proc.calls, Proc.lines, said = [], list(lines), []
    Proc.hold.clear()
    box = noca.Sandbox(announce=said.append, popen=Proc)
    noca.attach(box)
    assert box.start(goal)
    if stop:
        time.sleep(0.05)
        second = box.start("another")
        check(not second and pack.task_running(), "one job at a time, and Nimbus knows it is running")
        pack.stop_task()
    box._thread.join(5)
    return said


def offline() -> None:
    os.environ[noca.KEY] = "test-key-not-real"
    done = {"state": "completed", "final": {"conclusion": "It is **42**, see https://x.y/z"}}
    said = job({"state": "running"}, b"noise", done)
    check(said == ["The sandbox job is done. It is 42 , see"] or
          (len(said) == 1 and "42" in said[0] and "http" not in said[0] and "*" not in said[0]),
          "a finished job is announced once, fit to be heard")
    check("test-key" not in repr(Proc.calls) and "look something" not in repr(Proc.calls)
          and Proc.last.stdin.sent == b"test-key-not-real\nlook something up",
          "the key and the job go by stdin, not the command line")
    for name, lines in {"no conclusion": [{"state": "completed", "final": None}],
                        "failed": [{"state": "failed", "error": "no router"}],
                        "cut off": [{"state": "running"}], "silent": []}.items():
        check("didn't work out" in job(*lines)[0], f"{name}: not called done")
    said = job({"state": "running"}, None, {"state": "stopped"}, stop=True)
    check(said == ["I stopped the sandbox job."] and any("stop" in c for c in Proc.calls),
          "'stop' reaches the sandbox")

    def broken(*a, **k):
        raise FileNotFoundError("wsl.exe")

    out: list[str] = []
    box = noca.Sandbox(announce=out.append, popen=broken)
    box.start("x")
    box._thread.join(5)
    check("couldn't reach" in out[0], "no sandbox at all is a sentence, not a crash")

    keep = noca.installed
    noca.installed = lambda: False
    check(not noca.register() and registry.get("sandbox_job") is None,
          "not installed: the tool does not exist")
    noca.installed = lambda: True
    noca.register()
    noca.installed = keep
    Proc.calls = []
    noca.attach(noca.Sandbox(popen=Proc))
    ex = Executor(audit_path=ROOT / "data" / "test_noca.jsonl")
    try:
        ex.execute("sandbox_job", {"goal": "x"})
        asked = False
    except ConfirmationRequired:
        asked = True
    check(asked and not Proc.calls, "nothing starts without the phrase")

    keep_mb, noca.free_mb = noca.free_mb, lambda: 500
    try:
        registry.get("sandbox_job").handler(goal="x")
        full = False
    except RuntimeError as e:
        full = "too low on memory" in str(e)
    noca.free_mb = keep_mb
    check(full and not Proc.calls and keep_mb() > 0, "a full PC is left alone, and it says why")

    route = (ROOT / "scripts/noca/route.sh").read_text(encoding="utf-8")
    model = re.search(r'^MODEL="(.+)"$', route, re.M).group(1)
    check(model == noca.MODEL and model.endswith(":free"), "one model, named twice, and free")
    seal = (ROOT / "scripts/noca/root.sh").read_text(encoding="utf-8")
    seal2 = (ROOT / "scripts/noca/target.sh").read_text(encoding="utf-8")
    check("[interop]\nenabled=false" in seal and "[automount]\nenabled=false" in seal
          and "chmod 700 /run/WSL" in seal2 and "usermod -aG docker desk" not in seal + seal2,
          "the setup still seals the sandbox off")


def live(goal: str) -> None:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=True)
    t0 = time.monotonic()
    said: list[str] = []
    box = noca.Sandbox(announce=said.append)
    box.start(goal)
    last = None
    while box.active:
        now = (box.status.get("state"), box.status.get("used_requests"),
               [s.get("status") for s in box.status.get("steps") or []])
        if now != last:
            print(f"{time.monotonic() - t0:6.1f}s {now}", flush=True)
            last = now
        time.sleep(1)
    print(f"{time.monotonic() - t0:6.1f}s NIMBUS: {said}")
    check(box.status.get("state") == "completed", "the sandbox finished the job")


if "--live" in sys.argv:
    live(sys.argv[-1])
else:
    offline()
print(f"\n{sum(results)}/{len(results)} checks hold")
sys.exit(0 if all(results) else 1)
