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


def relay() -> None:
    """The free-model relay, against a pretend provider on this PC."""
    import urllib.error
    import urllib.request
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from importlib.machinery import SourceFileLoader

    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    m = SourceFileLoader("nimbus_models", str(ROOT / "scripts/noca/nimbus-models")).load_module()
    sys.dont_write_bytecode = keep
    seen: list[dict] = []
    down: set[str] = set()

    class Up(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body | {"auth": self.headers["Authorization"]})
            raw = json.dumps({"choices": [{"message": {"tool_calls": [
                {"id": "c1", "extra_content": {"google": {"thought_signature": "SIG"}}}]}}]}).encode()
            self.send_response(429 if body["model"] in down else 200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    up = HTTPServer(("127.0.0.1", 0), Up)
    url = f"http://127.0.0.1:{up.server_port}/"
    srv = m.serve(m.Models({"gemini": "G", "openrouter": "O"},
                           [("gemini", url, "one"), ("openrouter", url, "two")],
                          careful=("gemini", url, "wise")), "tok", 0)
    for s in (up, srv):
        threading.Thread(target=s.serve_forever, daemon=True).start()

    def ask(token="tok", **body):
        req = urllib.request.Request(
            f"http://127.0.0.1:{srv.server_port}/v1/chat/completions",
            json.dumps({"model": "nimbus/free", "messages": [], **body}).encode(),
            {"Authorization": f"Bearer {token}"})
        try:
            return urllib.request.urlopen(req, timeout=10).status
        except urllib.error.HTTPError as e:
            return e.code

    check(ask("guess") == 401 and not seen, "the sandboxed agent cannot spend your keys")
    turn = [{"role": "assistant", "tool_calls": [{"id": i, "function": {}}]} for i in ("c1", "c9")]
    ask(store=True)
    ask(messages=turn)
    sig = [t["tool_calls"][0]["extra_content"]["google"]["thought_signature"]
           for t in seen[1]["messages"]]
    check("store" not in seen[0] and sig == ["SIG", m.SKIP],
          "Gemini gets its own signatures back and nothing it would refuse")
    down.add("one")
    ok = ask()
    check(ok == 200 and [(s["model"], s["auth"]) for s in seen[2:]] ==
          [("one", "Bearer G"), ("two", "Bearer O")], "a busy model hands over, each with its own key")
    ask()
    check(seen[-1]["model"] == "two" and len(seen) == 5, "and is left to rest")
    down.add("two")
    check(ask() == 503, "all busy is an error NOCA can retry, not a hang")
    ask(tools=[{"type": "function", "function": {"name": "assess"}}])
    check(seen[-1]["model"] == "wise", "judging whether it is done goes to the careful model")
    up.shutdown()
    srv.shutdown()


def offline() -> None:
    os.environ[noca.KEYS["gemini"]] = "test-key-not-real"
    os.environ.pop(noca.KEYS["openrouter"], None)
    done = {"state": "completed", "final": {"conclusion": "It is **42**, see https://x.y/z"}}
    said = job({"state": "running"}, b"noise", done)
    check(said == ["The sandbox job is done. It is 42 , see"] or
          (len(said) == 1 and "42" in said[0] and "http" not in said[0] and "*" not in said[0]),
          "a finished job is announced once, fit to be heard")
    check("test-key" not in repr(Proc.calls) and "look something" not in repr(Proc.calls)
          and Proc.last.stdin.sent == b'{"gemini": "test-key-not-real"}\nlook something up',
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

    relay()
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
