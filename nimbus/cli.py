"""The `nimbus` command. One door to everything a person needs to do.

    nimbus             start it (or set it up, the first time)
    nimbus setup       keys, voice, microphone test
    nimbus stop        finish up and close
    nimbus status      is it running?
    nimbus talk        run in this window, to watch what it hears
    nimbus doctor      find out why something is not working
    nimbus autostart   on | off
    nimbus update      get the newest version
    nimbus uninstall   remove it

`update` and `uninstall` replace or delete the Python this runs on, so nimbus.cmd hands
those two to install.ps1 before Python is ever started.
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(r'^version = "([^"]+)"', text, re.M)[1]


def setup(args: argparse.Namespace) -> int:
    import webbrowser

    from .setup_server import Setup

    s = Setup()
    url = s.serve()
    print("Nimbus setup is open in your browser. If it is not, open this link:\n")
    print(f"  {url}\n")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        go = s.wait()
    except KeyboardInterrupt:
        return 1
    return start(args) if go else 0


def start(args: argparse.Namespace) -> int:
    from . import lifecycle
    from .setup_server import is_ready

    if lifecycle.assistant():
        lifecycle.open_window()
        print('Nimbus is already running. Say "Hey Nimbus".')
        return 0
    if args.command != "setup" and not is_ready():
        print("Nimbus is not set up yet.")
        return setup(args)
    print("Waking Nimbus up. This can take a minute.")
    if not lifecycle.start():
        print("Nimbus did not start. The last lines of its log:\n")
        print("\n".join("  " + ln for ln in _tail(lifecycle.LOG, 12)))
        print("\nRun `nimbus doctor` to find out why.")
        _alert("Nimbus could not start.\n\nOpen a terminal and type:  nimbus doctor")
        return 1
    lifecycle.open_window()
    print('Nimbus is running. Say "Hey Nimbus".  To close it: nimbus stop')
    return 0


def stop(_args: argparse.Namespace) -> int:
    from . import lifecycle

    print("Nimbus has stopped." if lifecycle.stop() else "Nimbus was not running.")
    return 0


def status(_args: argparse.Namespace) -> int:
    from . import lifecycle

    pid = lifecycle.assistant()
    print(f"Nimbus {version()} is " + (
        "running." if lifecycle.ready() else "waking up." if pid else "not running."))
    return 0 if pid else 1


def talk(args: argparse.Namespace) -> int:
    return subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "nimbus_live.py"),
                           *args.rest], cwd=ROOT).returncode


def autostart(args: argparse.Namespace) -> int:
    import nimbus_service

    return {"on": nimbus_service.install, "off": nimbus_service.uninstall,
            None: nimbus_service.status}[args.switch]()


def _alert(text: str) -> None:
    """Started from the Start menu there is no window to print in, so open one."""
    if sys.stdout is None and os.name == "nt":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, "Nimbus", 0x30)


def _tail(path: Path, n: int) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except OSError:
        return ["(no log)"]


def diagnose() -> list[tuple[bool, str, str]]:
    """(fine, what was checked, what to do about it). Says nothing personal."""
    import shutil

    from . import assets, lifecycle, setup_server

    rows: list[tuple[bool, str, str]] = []
    free = shutil.disk_usage(ROOT).free
    rows.append((free > 1e9, f"Disk space: {free / 1e9:.1f} GB free",
                 "Free up at least 1 GB on this drive."))

    works = 0
    for name, (var, _) in setup_server.KEYS.items():
        key = os.environ.get(var)
        if not key:
            continue
        ok, message = setup_server.try_key(name, key)
        works += ok
        rows.append((ok, f"{name.title()} key: {message}", "Run `nimbus setup` to replace it."))
    local = setup_server.local_model()
    if local:
        rows.append((True, "Local model: installed", ""))
    if not works and not local:
        rows.append((False, "Nothing to think with", "Run `nimbus setup` and add a free key."))

    rows.append((assets.voice_ready(), "Voice files", "Run `nimbus setup` and press Download."))
    model = assets.ears_model()
    where = "graphics card" if assets.has_gpu() else "processor"
    rows.append((assets.ears_ready(), f"Hearing: {model} on the {where}",
                 "Run `nimbus setup` and press Download."))
    try:
        import webrtcvad

        webrtcvad.Vad(2)
        rows.append((True, "Microphone gate", ""))
    except Exception:  # noqa: BLE001
        rows.append((False, "Microphone gate", "Run `nimbus update` to repair the install."))
    for kind, label in (("input", "Microphone"), ("output", "Speakers")):
        found = bool(setup_server._device(kind))
        rows.append((found, f"{label}: {'found' if found else 'none'}",
                     "Plug one in, or choose it in Windows Settings, System, Sound."))
    if os.name == "nt":
        from . import private

        open_ = [p.name for p in (ROOT / ".env", ROOT / "data")
                 if p.exists() and not private.is_private(p)]
        rows.append((not open_, "Keys and memory: " + (
            "only you can open them" if not open_ else "other accounts on this PC may be able to"),
            "Start Nimbus once. It closes them."))
    rows.append((True, "Window: " + ("installed" if lifecycle.window_exe() else
                                     "not installed (Nimbus works without it)"), ""))
    rows.append((True, "Running: " + ("yes" if lifecycle.assistant() else "no"), ""))
    return rows


def activity(args: argparse.Namespace) -> int:
    """What it did and what it was refused, newest last. Stays on this PC."""
    import json
    import time

    from .tools import AUDIT_LOG, guard

    said = {"ok": "did", "awaiting_confirmation": "asked", "confirmation_refused": "you said no",
            "confirmation_expired": "no answer", "hands_off": "held back", "denied": "refused",
            "error": "failed", "unknown_tool": "no such action"}
    rows = []
    for line in _tail(AUDIT_LOG, 5000):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and (args.all or guard.acts(str(r.get("tool")))):
            rows.append(r)
    for r in rows[-args.last:]:
        a = guard.tidy(r.get("args") or {}, 60)
        what = ", ".join(str(v) for k, v in a.items() if v != "" and k not in ("hwnd", "token"))
        print(f"  {time.strftime('%d %b %H:%M', time.localtime(r.get('ts', 0)))}  "
              f"{said.get(r.get('outcome'), r.get('outcome')):<12} "
              f"{str(r.get('tool')).replace('_', ' ')}{': ' + what if what else ''}")
    if not rows:
        print("Nimbus has not acted on this computer yet.")
    print(f"\nControl: {guard.mode()} (look, ask or normal). Change it by voice.")
    return 0


def doctor(_args: argparse.Namespace) -> int:
    print(f"Nimbus {version()}, Python {platform.python_version()}, "
          f"Windows {platform.version()}\n")
    rows = diagnose()
    for ok, what, fix in rows:
        print(f"  {'ok ' if ok else 'BAD'}  {what}" + ("" if ok else f"\n         {fix}"))
    bad = sum(not ok for ok, _, _ in rows)
    print(f"\n{'Everything looks fine.' if not bad else f'{bad} to fix.'} "
          "This report has no keys and nothing you said, so it is safe to share.")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nimbus", description="Hey Nimbus. A voice assistant "
                                 "that runs on your own PC.",
                                 epilog="update and uninstall are also available.")
    ap.add_argument("--version", action="version", version=f"Nimbus {version()}")
    ap.set_defaults(run=start, no_browser=False, command="start")
    sub = ap.add_subparsers(dest="command", metavar="command")
    for name, fn, text in (("start", start, "start in the background"),
                           ("setup", setup, "keys, voice, microphone test"),
                           ("stop", stop, "finish up and close"),
                           ("status", status, "is it running?"),
                           ("talk", talk, "run in this window"),
                           ("doctor", doctor, "find out why something is not working"),
                           ("activity", activity, "what it did on this computer"),
                           ("autostart", autostart, "start when you sign in: on or off")):
        p = sub.add_parser(name, help=text)
        p.set_defaults(run=fn)
        if name in ("start", "setup"):
            p.add_argument("--no-browser", action="store_true",
                           help="print the setup link, do not open it")
        if name == "autostart":
            p.add_argument("switch", nargs="?", choices=("on", "off"))
        if name == "activity":
            p.add_argument("--last", type=int, default=25)
            p.add_argument("--all", action="store_true", help="include looking things up")
        if name == "talk":
            p.add_argument("rest", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return args.run(args)
