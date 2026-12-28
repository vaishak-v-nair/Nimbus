"""First run: the install is complete, setup is safe with keys, start and stop are clean.

None of it touches your .env, your microphone or the network.
Run:  uv run scripts/test_setup.py
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="nimbus-setup-"))
os.environ["NIMBUS_FAKE_AUDIO"] = str(TMP)
sys.path[:0] = [str(ROOT / "scripts" / "fixtures" / "fake_audio"), str(ROOT),
                str(ROOT / "scripts")]
from nimbus import assets, lifecycle, setup_server  # noqa: E402

results: list[bool] = []


def check(ok: object, msg: str) -> None:
    results.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


def refused(fn, *a, **k) -> bool:
    try:
        fn(*a, **k)
        return False
    except (ValueError, OSError):
        return True


# ---- a stranger's install has everything it imports --------------------------------
# 0.0.1 would not have started on any PC but the author's: webrtcvad, scipy and
# scikit-learn were imported, never declared, and nothing noticed.
print("Every import is declared")
import tomllib  # noqa: E402

NAMES = {"yaml": "pyyaml", "dotenv": "python-dotenv", "sklearn": "scikit-learn",
         "pil": "pillow", "webrtcvad": "webrtcvad-wheels", "faster_whisper": "faster-whisper",
         "kokoro_onnx": "kokoro-onnx", "piper": "piper-tts", "yt_dlp": "yt-dlp"}
# Behind an optional extra or a separate install, and each says so when it is missing.
OPTIONAL = {"torch", "TTS", "funasr", "pyarrow", "livekit", "smoke_test", "cuda_dlls",
            "nimbus", "nimbus_live", "nimbus_service", "ctranslate2"}
deps = {re.match(r"[A-Za-z0-9_-]+", d)[0].lower() for d in
        tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["dependencies"]}
missing = {}
for f in [*ROOT.glob("nimbus/**/*.py"), ROOT / "nimbus_live.py", ROOT / "nimbus_service.py",
          ROOT / "scripts" / "smoke_test.py"]:
    for n in ast.walk(ast.parse(f.read_text("utf-8"))):
        mods = ([a.name for a in n.names] if isinstance(n, ast.Import) else
                [n.module] if isinstance(n, ast.ImportFrom) and not n.level else [])
        for m in {m.split(".")[0] for m in mods}:
            if m in sys.stdlib_module_names or m in OPTIONAL:
                continue
            if NAMES.get(m.lower(), m.lower()) not in deps:
                missing[m] = f.name
check(not missing, f"nothing imported is undeclared {missing or ''}")
heavy = deps & {"torch", "trl", "peft", "bitsandbytes", "datasets", "accelerate"}
check(not heavy, "training packages are not forced on everyone")

# ---- .env ---------------------------------------------------------------------------
print("\nSaving a key")
env = TMP / "env"
env.write_text("# mine\nGROQ_API_KEY=old\nOTHER=keep me = yes\n", encoding="utf-8")
assets.save_env("GROQ_API_KEY", "gsk_new", env)
assets.save_env("OPENROUTER_KEY", "sk-or-v1-x", env)
check(env.read_text("utf-8") == "# mine\nGROQ_API_KEY=gsk_new\nOTHER=keep me = yes\n"
      "OPENROUTER_KEY=sk-or-v1-x\n", "changes one line and leaves the rest alone")
check(refused(assets.save_env, "GROQ_API_KEY", "x\nNIMBUS_ALLOW_PAID=1", env)
      and "PAID" not in env.read_text("utf-8"),
      "a pasted key cannot smuggle in another setting")

# ---- downloads ----------------------------------------------------------------------
print("\nDownloading")
BLOB = os.urandom(700_000)
asked: list[str | None] = []


class Files(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        rng = self.headers.get("Range")
        asked.append(rng)
        start = int(rng[6:-1]) if rng else 0
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(BLOB) - start))
        self.end_headers()
        self.wfile.write(BLOB[start:])

    def log_message(self, *a):
        pass


srv = ThreadingHTTPServer(("127.0.0.1", 0), Files)
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_address[1]}/v"
good = assets.File("voice.bin", url, len(BLOB), hashlib.sha256(BLOB).hexdigest())
(TMP / "voice.bin.part").write_bytes(BLOB[:300_000])
seen: list[int] = []
path = assets.fetch(good, TMP, lambda n, t: seen.append(n))
check(path.read_bytes() == BLOB and asked == ["bytes=300000-"] and seen[-1] == len(BLOB),
      "a broken download carries on from where it stopped")
assets.fetch(good, TMP)
check(len(asked) == 1, "a file already here is not fetched again")
bad = assets.File("tampered.bin", url, len(BLOB), "0" * 64)
check(refused(assets.fetch, bad, TMP) and not (TMP / "tampered.bin").exists()
      and not (TMP / "tampered.bin.part").exists(), "a file that is not the real one is thrown away")
srv.shutdown()

# ---- the setup page -----------------------------------------------------------------
print("\nThe setup page")
SECRET = "gsk_" + "s3cret" * 5
assets.ENV = TMP / "page-env"
for var, _ in setup_server.KEYS.values():
    os.environ.pop(var, None)
setup_server.local_model = lambda: False
setup_server.try_key = lambda p, k: (k == SECRET, "This key works." if k == SECRET else "Rejected.")
s = setup_server.Setup()
link = s.serve()
base, token = link.split("/#")
port = int(base.rsplit(":", 1)[1])


def ask(path: str, body: dict | None = None, **headers: str) -> tuple[int, dict]:
    h = {"X-Nimbus-Setup": token} | {k.replace("_", "-"): v for k, v in headers.items()}
    r = urllib.request.Request(base + path, headers=h,
                               data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(r, timeout=30) as x:
            return x.status, json.loads(x.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


check(ask("/api/status")[0] == 200, "answers its own page")
check(ask("/api/status", X_Nimbus_Setup="")[0] == 403, "refuses a request without the secret")
check(ask("/api/hear", {}, X_Nimbus_Setup="guess")[0] == 403, "and never opens the microphone for one")
check(ask("/api/key", {"provider": "groq", "key": SECRET}, Origin="https://example.com")[0] == 403,
      "refuses a website even with the secret")
check(ask("/api/status", Host=f"example.com:{port}")[0] == 403, "refuses a domain re-pointed here")
check(ask("/api/key", {"provider": "groq", "key": "wrong"})[1]["ok"] is False
      and not assets.ENV.exists(), "a key that does not work is not saved")
code, r = ask("/api/key", {"provider": "groq", "key": f"  {SECRET}\n"})
check(r["ok"] and f"GROQ_API_KEY={SECRET}" in assets.ENV.read_text("utf-8"),
      "a key that works is saved, stray spaces and all")
check(SECRET not in json.dumps([r, ask("/api/status")[1]]) and ask("/api/status")[1]["keys"]["groq"],
      "and is never sent back to the page")
check(ask("/api/key", {"provider": "__class__", "key": SECRET})[0] == 400
      and ask("/api/serve", {})[0] == 400, "nothing but the listed actions can be called")

import numpy as np  # noqa: E402
import smoke_test as st  # noqa: E402

st.transcribe = lambda a: "hello nimbus"
check("Nothing came through" in ask("/api/hear", {})[1]["message"], "a silent microphone is explained")
import wave  # noqa: E402

t = np.arange(16_000 * 3) / 16_000
with wave.open(str(TMP / "say.wav"), "wb") as w:
    w.setnchannels(1), w.setsampwidth(2), w.setframerate(16_000)
    w.writeframes((np.sin(t * 1400) * 9000).astype(np.int16).tobytes())
check(ask("/api/hear", {})[1] == {"ok": True, "heard": "hello nimbus", "message": ""},
      "a working one shows what was heard")
from nimbus.agent import Agent, shares_memory  # noqa: E402

check(shares_memory() and ask("/api/options", {"memory": False})[0] == 200
      and not shares_memory(), "what it remembers about you can be kept off the internet")
sent: list[str] = []
a = Agent.__new__(Agent)
a.system = a.system_conversation = "Be brief."
a._memory_context, a._direction, a.history = "- likes filter coffee", "", []
for share in ("0", "1"):
    os.environ["NIMBUS_SHARE_MEMORY"] = share
    sent.append(json.dumps(a._messages(tools=False)))
check("coffee" not in sent[0] and "coffee" in sent[1], "and then no remembered fact is in the request")
threading.Timer(0.2, lambda: ask("/api/finish", {"start": True})).start()
check(s.wait() is True, "Start Nimbus closes setup and starts it")

# ---- starting and stopping ----------------------------------------------------------
print("\nStopping")
flag = TMP / "stop"
req = lifecycle.StopRequest(flag, every_s=0.05)
before = bool(req)
flag.write_text("")
time.sleep(0.08)
check(not before and bool(req), "the voice loop notices `nimbus stop`")
mine = TMP / "pid"
mine.write_text(str(os.getpid()))
check(lifecycle._running(mine, "python") == os.getpid(), "finds a running Nimbus")
if os.name == "nt":
    check(lifecycle._running(mine, "nimbus") == 0,
          "a reused process id is never mistaken for Nimbus, so never closed")
mine.write_text("999999")
check(lifecycle._running(mine, "python") == 0, "a crash leaves nothing 'running'")

# ---- the Windows scripts ------------------------------------------------------------
print("\nThe installer")
for f in ("install.ps1", "nimbus.cmd", "Install Nimbus.cmd"):
    check((ROOT / f).read_bytes().isascii(), f"{f} is plain ASCII, as Windows PowerShell 5.1 needs")
if os.name == "nt":
    # A pretend uv that only prints what it was asked, so no library is ever touched.
    with tempfile.TemporaryDirectory(prefix="nimbus cmd ") as d:
        app = Path(d)
        (app / "nimbus.cmd").write_bytes((ROOT / "nimbus.cmd").read_bytes())
        (app / "uv.cmd").write_text("@echo uv %*\n")

        def asked() -> str:
            return subprocess.run(["cmd", "/c", str(app / "nimbus.cmd"), "status"], cwd=d,
                                  env={**os.environ, "PATH": d + os.pathsep + os.environ["PATH"]},
                                  capture_output=True, text=True, timeout=20).stdout.strip()
        plain = asked()
        (app / ".venv/Lib/site-packages/trl").mkdir(parents=True)
        training = asked()
    check(plain.startswith("uv run") and "--no-sync" not in plain and plain.endswith("status"),
          "from source, starting keeps the libraries matched to the code")
    check("--no-sync" in training and training.endswith("status"),
          "but never replaces libraries that training needs")
told = [p.name for p in (ROOT / "README.md", ROOT / "Install Nimbus.cmd")
        if re.search(r"\|\s*(iex|Invoke-Expression)", p.read_text("utf-8"), re.I)]
check(not told, "nobody is told to paste a command into PowerShell (Defender blocks it)")

failed = results.count(False)
print(f"\n{len(results) - failed}/{len(results)} first-run checks hold")
sys.exit(1 if failed else 0)
