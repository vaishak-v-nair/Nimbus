"""Starting, stopping and describing a running Nimbus, for the `nimbus` command.

Nimbus runs as up to three processes: the supervisor (nimbus_service.py), the assistant
it keeps alive (nimbus_live.py), and the window. Each leaves its process id in data/.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from .resilience import LOCK, SingleInstance

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
STOP = DATA / "stop"                      # its existence asks the assistant to finish up
SERVICE = DATA / "service.lock"
WINDOW = DATA / "window.pid"
LOG = DATA / "logs" / "nimbus.log"

# Hidden, and outside this console's group: closing the terminal must not end Nimbus.
_DETACHED = 0x08000000 | 0x00000200 if os.name == "nt" else 0   # NO_WINDOW | NEW_GROUP


def _pid(path: Path) -> int:
    try:
        return int(path.read_text(encoding="utf-8").strip() or 0)
    except (OSError, ValueError):
        return 0


def _running(path: Path, *names: str) -> int:
    """The process id in `path`, if it is alive AND still the program that wrote it.

    Windows reuses process ids, so a file left by a crash can name somebody else's
    program. Nothing here may ever stop one of those.
    """
    pid = _pid(path)
    if not pid:
        return 0
    if os.name != "nt":
        return pid if SingleInstance._alive(pid) else 0
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
                             capture_output=True, text=True, encoding="utf-8",
                             errors="replace", timeout=10,
                             creationflags=0x08000000).stdout.lower()
    except (OSError, subprocess.TimeoutExpired):
        return 0
    return pid if any(out.lstrip().startswith(f'"{n}') for n in names) else 0


def assistant() -> int:
    return _running(LOCK, "python")


def service() -> int:
    return _running(SERVICE, "python")


def window() -> int:
    return _running(WINDOW, "nimbus")


def window_exe() -> Path | None:
    for p in (ROOT / "bin" / "Nimbus HUD.exe",
              ROOT / "hud" / "src-tauri" / "target" / "release" / "Nimbus HUD.exe"):
        if p.is_file():
            return p
    return None


def open_window() -> bool:
    if window():
        return True
    exe = window_exe()
    if not exe:
        return False
    p = subprocess.Popen([str(exe)], cwd=ROOT, creationflags=_DETACHED,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    DATA.mkdir(exist_ok=True)
    WINDOW.write_text(str(p.pid), encoding="utf-8")
    return True


def start(wait_s: float = 120) -> bool:
    """Start in the background and wait until the assistant answers. False if it died."""
    if assistant():
        return True
    STOP.unlink(missing_ok=True)
    if not service():
        LOG.parent.mkdir(parents=True, exist_ok=True)
        if LOG.exists():
            LOG.replace(LOG.with_suffix(".previous.log"))      # one run back, no further
        with LOG.open("w", encoding="utf-8") as out:
            child = subprocess.Popen(
                [sys.executable, "-X", "utf8", "-u", str(ROOT / "nimbus_service.py"), "--hud"],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                creationflags=_DETACHED)
    else:
        child = None
    end = time.time() + wait_s
    while time.time() < end:
        if ready():
            return True
        if child and child.poll() is not None:
            return False
        time.sleep(0.5)
    return False


def ready() -> bool:
    """Answering, not merely alive: loading the speech model takes a while."""
    import httpx

    if not assistant():
        return False
    try:
        port = _pid(DATA / "hud_port")
        return bool(port) and httpx.get(f"http://127.0.0.1:{port}/state",
                                        timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def stop(wait_s: float = 25) -> bool:
    """Ask first, so the session is remembered; insist only if that does not work."""
    pids = [p for p in (assistant(), service()) if p]
    if pids:
        STOP.parent.mkdir(exist_ok=True)
        STOP.write_text("", encoding="utf-8")
        end = time.time() + wait_s
        while time.time() < end and (assistant() or service()):
            time.sleep(0.5)
        # The supervisor first, or it would bring the assistant straight back.
        for p in (service(), assistant()):
            if p:
                _kill(p)
    STOP.unlink(missing_ok=True)
    w = window()
    if w:
        _kill(w)
    WINDOW.unlink(missing_ok=True)
    return bool(pids or w)


def _kill(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True,
                       creationflags=0x08000000)
    else:
        os.kill(pid, 15)


class StopRequest:
    """Polled by the voice loop thirty times a second, so it looks at the disk twice."""

    def __init__(self, path: Path = STOP, every_s: float = 0.5) -> None:
        self.path, self.every_s = path, every_s
        self._next, self._asked = 0.0, False

    def __bool__(self) -> bool:
        now = time.monotonic()
        if now >= self._next:
            self._next = now + self.every_s
            self._asked = self.path.exists()
        return self._asked
