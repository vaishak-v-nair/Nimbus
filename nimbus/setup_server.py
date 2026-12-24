"""First-run setup, as a page in the person's own browser.

Until 0.1.0 the first run was: read the README, make an account, find `.env`, paste a
key on the right line, run a script, and talk to it hoping. Each of those loses people,
and the ones it keeps still do not know whether the microphone works.

This serves one page on 127.0.0.1 that does it all and shows the result: checks a key
against the provider before saving it, fetches the voice, plays it, and listens to one
sentence and prints what it heard. When the page says ready, it has been demonstrated.

THE KEYS ARE WHY THIS IS CAREFUL. The page can write `.env` and open the microphone, so:

  a secret in the link   every request must carry it; it sits after the #, which a
                         browser never sends or logs
  localweb.allowed       and the request must come from this page, not another site
  one way only           a key goes in and never comes back out; the page is told only
                         that one is there
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import assets, localweb

PAGE = Path(__file__).with_name("setup.html")
log = logging.getLogger("nimbus.setup")

IDLE_S = 600                 # a forgotten tab should not hold a server open for ever
HEAR_S = 4.0
SR = 16_000

# provider: (.env name, where to ask "is this key any good?")
# OpenRouter's /models answers anyone, key or not, so it is asked about the key itself.
KEYS = {
    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1/models"),
    "google": ("GOOGLE_AI_STUDIO_KEY",
               "https://generativelanguage.googleapis.com/v1beta/openai/models"),
    "openrouter": ("OPENROUTER_KEY", "https://openrouter.ai/api/v1/key"),
}


def try_key(provider: str, key: str) -> tuple[bool, str]:
    """(works, what to tell the person). Costs nothing: no model is called."""
    import httpx

    try:
        r = httpx.get(KEYS[provider][1], headers={"Authorization": f"Bearer {key}"},
                      timeout=15)
    except httpx.HTTPError:
        return False, "Could not reach the provider. Check your internet connection."
    if r.status_code == 200:
        return True, "This key works."
    if r.status_code in (400, 401, 403):
        return False, "The provider rejected this key. Copy it again, all of it."
    if r.status_code == 429:
        return True, "This key works, but it is over its limit right now."
    return False, f"The provider answered with an error ({r.status_code}). Try again."


def local_model() -> bool:
    """Is there an Ollama model Nimbus can use? Then no key is needed at all."""
    import httpx

    try:
        r = httpx.get("http://localhost:11434/api/tags", timeout=1.5)
        have = {m["name"] for m in r.json().get("models", [])}
    except (httpx.HTTPError, ValueError, KeyError):
        return False
    return bool(have & {"qwen3.5:4b", "qwen3:1.7b"})


def have_key() -> bool:
    return any(os.environ.get(var) for var, _ in KEYS.values())


def is_ready() -> bool:
    """Enough to hold a conversation: something to think with, a voice, and ears."""
    return ((have_key() or local_model()) and assets.voice_ready() and assets.ears_ready())


class Setup:
    def __init__(self) -> None:
        self.token = secrets.token_urlsafe(24)
        self.seen = time.monotonic()
        self.done = threading.Event()
        self.start_after = False
        self.level = 0.0
        self.download = {"state": "idle", "done": 0, "total": 0, "error": ""}
        self._audio = threading.Lock()        # one microphone, one pair of speakers
        self._dl = threading.Lock()
        self._local = local_model()
        self._voice, self._ears = assets.voice_ready(), assets.ears_ready()
        if self._voice and self._ears:
            self.download["state"] = "done"

    # ---------- what the page can ask ----------

    def status(self) -> dict:
        d = dict(self.download)
        if d["state"] == "running" and self._voice:
            d["done"] = sum(f.size for f in assets.VOICE) + assets.ears_bytes()
        d["done"] = min(d["done"], d["total"])
        return {"keys": {p: bool(os.environ.get(v)) for p, (v, _) in KEYS.items()},
                "local": self._local, "download": d, "microphone": _device("input"),
                "speakers": _device("output"), "level": round(self.level, 3),
                "hands": os.environ.get("NIMBUS_HANDS", "1") != "0",
                "memory": os.environ.get("NIMBUS_SHARE_MEMORY", "1") != "0",
                "autostart": _autostart()}

    def key(self, provider: str = "", key: str = "", **_: Any) -> dict:
        if provider not in KEYS:
            raise ValueError("unknown provider")
        key = key.strip()
        if not key:
            raise ValueError("Paste a key first.")
        if len(key) > 400 or not assets._VALUE.fullmatch(key):
            raise ValueError("That does not look like a key. It should have no spaces.")
        ok, message = try_key(provider, key)
        if ok:
            assets.save_env(KEYS[provider][0], key)
        return {"ok": ok, "message": message}

    def fetch(self, **_: Any) -> dict:
        with self._dl:
            if self.download["state"] in ("running", "done"):
                return {"ok": True}
            voice = 0 if self._voice else sum(f.size for f in assets.VOICE)
            total = sum(f.size for f in assets.VOICE) + assets.EARS_BYTES.get(
                assets.ears_model(), 500_000_000)
            self.download = {"state": "running", "error": "", "total": total,
                             "done": total - voice if self._ears else 0}
        threading.Thread(target=self._fetch, daemon=True, name="setup-download").start()
        return {"ok": True}

    def _fetch(self) -> None:
        try:
            assets.fetch_voice(lambda n, _t: self.download.update(done=n))
            self._voice = True
            assets.fetch_ears()
            self._ears = True
            self.download.update(state="done", done=self.download["total"])
        except Exception as e:  # noqa: BLE001 - shown to the person, who can retry
            log.warning("download failed: %s", e)
            self.download.update(state="failed", error=(
                str(e) if isinstance(e, OSError) and "damaged" in str(e) else
                "The download stopped. Check your connection and disk space, then try "
                "again. It carries on from where it was."))

    def speak(self, **_: Any) -> dict:
        import sounddevice as sd

        with self._audio:
            render, sr = _speech()._load_voice(_voice_name())
            sd.play(render("Hello. I'm Nimbus. If you can hear this, your speakers "
                           "are working."), sr)
            sd.wait()
        return {"ok": True}

    def hear(self, **_: Any) -> dict:
        import numpy as np
        import sounddevice as sd

        st = _speech()
        with self._audio:
            chunks: list[np.ndarray] = []

            def grab(data, _frames, _t, _status) -> None:  # noqa: ANN001
                chunks.append(data[:, 0].copy())
                self.level = float(np.abs(data).max())

            try:
                with sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                                    callback=grab):
                    time.sleep(HEAR_S)
            finally:
                self.level = 0.0
            audio = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
            h = st.audio_health(audio)
            if h["peak"] < 0.02:
                return {"ok": False, "heard": "", "message":
                        "Nothing came through. Check that the right microphone is chosen "
                        "in Windows Settings, System, Sound, and that desktop apps may "
                        "use it in Privacy & security, Microphone."}
            heard = (st.transcribe(audio) or "").strip()
        if h["clipped"] > st.CLIP_FRACTION:
            return {"ok": False, "heard": heard, "message":
                    "Your microphone is too loud, so words get garbled. Lower its volume "
                    "in Windows Settings, System, Sound."}
        if not heard:
            return {"ok": False, "heard": "", "message":
                    "I heard sound but no words. Move closer and try again."}
        return {"ok": True, "heard": heard, "message": ""}

    def options(self, hands: bool | None = None, autostart: bool | None = None,
                memory: bool | None = None, **_: Any) -> dict:
        if memory is not None:
            assets.save_env("NIMBUS_SHARE_MEMORY", "1" if memory else "0")
        if hands is not None:
            assets.save_env("NIMBUS_HANDS", "1" if hands else "0")
        if autostart is not None:
            import nimbus_service

            (nimbus_service.install if autostart else nimbus_service.uninstall)()
        return {"ok": True}

    def finish(self, start: bool = True, **_: Any) -> dict:
        self.start_after = bool(start)
        threading.Timer(0.5, self.done.set).start()       # after this reply has gone out
        return {"ok": True}

    # ---------- serving ----------

    ACTIONS = {"/api/key": "key", "/api/fetch": "fetch", "/api/speak": "speak",
               "/api/hear": "hear", "/api/options": "options", "/api/finish": "finish"}

    def serve(self, port: int = 0) -> str:
        setup = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, code: int, body: bytes, kind: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Security-Policy",
                                 "default-src 'none'; style-src 'unsafe-inline'; "
                                 "script-src 'unsafe-inline'; connect-src 'self'; "
                                 "img-src data:; frame-ancestors 'none'")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, code: int, payload: dict) -> None:
                self._send(code, json.dumps(payload).encode(), "application/json")

            def _local(self) -> bool:
                p = self.server.server_address[1]
                return localweb.allowed(self.headers, p, localweb.own(p))

            def _trusted(self) -> bool:
                given = self.headers.get("X-Nimbus-Setup", "")
                if self._local() and secrets.compare_digest(given.encode(),
                                                            setup.token.encode()):
                    setup.seen = time.monotonic()
                    return True
                self._json(403, {"ok": False, "message":
                                 "This page has expired. Run Nimbus setup again."})
                return False

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/" and self._local():
                    self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif self.path == "/api/status":
                    if self._trusted():
                        self._json(200, setup.status())
                else:
                    self._json(404, {"ok": False, "message": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._trusted():
                    return
                name = setup.ACTIONS.get(self.path)
                try:
                    size = int(self.headers.get("Content-Length") or 0)
                    if not name or not 0 <= size <= 4096:
                        raise ValueError("not found")
                    asked = json.loads(self.rfile.read(size) or b"{}")
                    if not isinstance(asked, dict):
                        raise ValueError("not understood")
                    self._json(200, getattr(setup, name)(**asked))
                except (ValueError, TypeError) as e:
                    self._json(400, {"ok": False, "message": str(e)})
                except Exception as e:  # noqa: BLE001 - e.g. no audio device at all
                    log.warning("%s failed: %s", name, e)
                    self._json(500, {"ok": False, "message":
                                     f"That did not work: {str(e).splitlines()[0][:160]}"
                                     if str(e) else "That did not work."})

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.server.server_address[1]}/#{self.token}"

    def wait(self) -> bool:
        """Block until the person finishes or walks away. True to start Nimbus."""
        while not self.done.wait(2):
            busy = self.download["state"] == "running" or self._audio.locked()
            if not busy and time.monotonic() - self.seen > IDLE_S:
                break
        self.server.shutdown()
        self.server.server_close()
        return self.done.is_set() and self.start_after


def _speech():
    """The same ears and voice the assistant uses, not a second copy of them."""
    import sys

    folder = str(assets.ROOT / "scripts")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import smoke_test

    smoke_test.QUIET = True
    return smoke_test


def _voice_name() -> str:
    from .agent import load_persona

    return load_persona()[1]


def _device(kind: str) -> str:
    try:
        import sounddevice as sd

        return str(sd.query_devices(kind=kind)["name"])
    except Exception:  # noqa: BLE001 - no device is an answer, not a crash
        return ""


def _autostart() -> bool:
    if os.name != "nt":
        return False
    import winreg

    import nimbus_service as ns

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, ns.RUN_KEY.split("\\", 1)[1]) as k:
            # Another copy of Nimbus starting itself does not count as this one.
            return str(assets.ROOT).lower() in winreg.QueryValueEx(k, ns.VALUE)[0].lower()
    except OSError:
        return False
