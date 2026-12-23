"""NVIDIA's Open Computer Agent (NOCA), working on a computer that isn't yours.

Nimbus's own tasks (nimbus/hands/task.py) act on the real screen, so they stay careful:
small steps, words only, a question before anything risky. This is the other half. NOCA
looks at screenshots and has a browser and a terminal of its own, which makes it far more
able and far less safe - so it gets a private desktop inside a sealed Ubuntu on this PC
(scripts/noca/), whose account cannot reach Windows, your files, or your home network.

  ASKS ONCE     the whole job needs the spoken confirm. Inside, it is not asked again:
                there is nothing of yours in there to protect.
  $0            only the free models listed in scripts/noca/nimbus-models are used.
  LEAVES HERE   the job's wording and pictures of the PRIVATE desktop go to that model's
                provider. Pictures of your own screen never do.
  UNTRUSTED     what comes back was read off web pages. It is spoken, never obeyed.

Not installed? Then the tool does not exist and nothing here runs.

NOCA: https://github.com/NVIDIA/NOCA, Apache-2.0, (c) NVIDIA. Installed, not bundled.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable

from .tools.base import Risk, registry

log = logging.getLogger("nimbus.noca")
DISTRO = "noca"
MAX_SECONDS = 900.0
MIN_FREE_MB = 3000
KEYS = {"gemini": "GOOGLE_AI_STUDIO_KEY", "openrouter": "OPENROUTER_KEY"}
_NO_WINDOW = 0x08000000


def installed() -> bool:
    if sys.platform != "win32" or os.environ.get("NIMBUS_NOCA", "1") == "0":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Lxss") as root:
            for i in range(winreg.QueryInfoKey(root)[0]):
                with winreg.OpenKey(root, winreg.EnumKey(root, i)) as k:
                    if winreg.QueryValueEx(k, "DistributionName")[0] == DISTRO:
                        return True
    except OSError:
        pass
    return False


def free_mb() -> int:
    """Memory free right now. The sandbox is a second computer; with a video render
    running there was 127 MB left and Ubuntu could not even wake (2026-12-23)."""
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in
            ("total", "free", "tpage", "fpage", "tvirt", "fvirt", "ext")]

    s = Status(size=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return int(s.free >> 20)


def _wsl(*args: str) -> list[str]:
    return ["wsl.exe", "-d", DISTRO, "-u", "noca", "--exec",
            "/usr/local/bin/nimbus-noca", *args]


def spoken(status: dict) -> str:
    """What to say when it ends. Only a finished, assessed task counts as done."""
    final = status.get("final") or {}
    said = str(final.get("conclusion") or "").strip()
    said = " ".join(re.sub(r"https?://\S+|[*_`#>|]", " ", said).split())[:400]
    state = status.get("state")
    if state == "completed" and said:
        return f"The sandbox job is done. {said}"
    if state == "stopped":
        return "I stopped the sandbox job."
    why = said or str(status.get("error") or "").strip()[:160] or "It ended without a result."
    return f"The sandbox job didn't work out. {why}"


class Sandbox:
    """One job at a time. `start` returns at once; the ending is announced."""

    def __init__(self, announce: Callable[[str], None] = lambda _t: None,
                 popen=subprocess.Popen) -> None:
        self.announce, self._popen = announce, popen
        self.goal, self.status = "", {}
        self._id = ""
        self._thread: threading.Thread | None = None
        self._stopping = threading.Event()
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, goal: str) -> bool:
        with self._lock:
            if self.active:
                return False
            self.goal, self.status = goal, {}
            self._id = f"n-{int(time.time())}"
            self._stopping.clear()
            self._thread = threading.Thread(target=self._run, daemon=True, name="nimbus-noca")
            self._thread.start()
            return True

    def stop(self) -> bool:
        if not self.active:
            return False
        if not self._stopping.is_set():
            self._stopping.set()
            threading.Thread(target=self._ask_stop, daemon=True).start()
        return True

    def _ask_stop(self) -> None:
        try:
            self._popen(_wsl("stop", self._id), stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        creationflags=_NO_WINDOW).wait(75)
        except Exception as e:  # noqa: BLE001
            log.warning("sandbox stop: %s", type(e).__name__)

    def _run(self) -> None:
        proc = timer = None
        try:
            proc = self._popen(_wsl("run", self._id), stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               creationflags=_NO_WINDOW)
            # By stdin, never argv: a command line is readable by every program here.
            keys = {k: os.environ[v] for k, v in KEYS.items() if os.environ.get(v)}
            proc.stdin.write(f"{json.dumps(keys)}\n{self.goal}".encode())
            proc.stdin.close()
            timer = threading.Timer(MAX_SECONDS, self.stop)
            timer.daemon = True
            timer.start()
            for raw in proc.stdout:
                try:
                    line = json.loads(raw.decode("utf-8", "replace"))
                except ValueError:
                    continue
                if isinstance(line, dict):
                    self.status = line
                    log.info("sandbox %s: %s", self._id, line.get("state"))
            proc.wait(10)
        except Exception as e:  # noqa: BLE001 - a broken sandbox must not break Nimbus
            log.warning("sandbox: %s", type(e).__name__)
            self.status = {"state": "failed", "error": "I couldn't reach the sandbox."}
        finally:
            if timer:
                timer.cancel()
            if proc and proc.poll() is None:
                proc.kill()
        if self._stopping.is_set() and self.status.get("state") != "completed":
            self.status = {"state": "stopped"}
        self.announce(spoken(self.status))


_box: Sandbox | None = None


def attach(box: Sandbox) -> None:
    global _box
    _box = box


def running() -> bool:
    return _box is not None and _box.active


def stop() -> bool:
    return _box is not None and _box.stop()


def register() -> bool:
    """Offer the tool, if the sandbox is there to run it."""
    if not installed():
        return False

    @registry.tool(
        name="sandbox_job", pack="noca", risk=Risk.CONFIRM,
        confirm_template="I'll have the sandbox computer {args[goal]} - say confirm.",
        description=("Hand a LONG web or research job to a separate, sealed-off computer "
                     "that has its own browser: 'in the sandbox, compare the prices of "
                     "three laptops', 'use the sandbox to look through that site'. It "
                     "cannot see this PC, its files, or any signed-in account, and takes "
                     "minutes. Only when the person says sandbox, NOCA or the other "
                     "computer. Anything on THIS screen is do_task."),
        parameters={"type": "object", "properties": {
            "goal": {"type": "string", "description": "the whole job, self-contained"}},
            "required": ["goal"]},
    )
    def sandbox_job(goal: str) -> str:
        if _box is None:
            raise RuntimeError("sandbox jobs only run while Nimbus is running live")
        if not any(os.environ.get(v) for v in KEYS.values()):
            raise RuntimeError("the sandbox needs a free Google or OpenRouter key in .env")
        if not _box.active and free_mb() < MIN_FREE_MB:
            raise RuntimeError("this PC is too low on memory to run the sandbox right now; "
                               "it needs about 3 gigabytes free")
        if not _box.start(goal):
            return f"The sandbox is already busy with: {_box.goal}."
        return ("Started. It takes a few minutes and will report by itself, so just say "
                "you are on it. Do not say it is done.")

    return True
