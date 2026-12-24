"""Keep Nimbus running. The supervisor, M4.

`nimbus_live.py` is the assistant. This is the thing that notices when it has died and
brings it back, which is the difference between an assistant and an application you
have to remember to launch.

    uv run nimbus_service.py                 supervise, restart on crash
    uv run nimbus_service.py --install       start at login (per-user)
    uv run nimbus_service.py --at-login      what that runs
    uv run nimbus_service.py --uninstall     remove it
    uv run nimbus_service.py --status        is it running, and what is in startup

Restarts use exponential backoff with a cap and a health reset, so a transient driver
failure recovers in seconds while a genuinely broken build retries slowly instead of
pinning a core. Ctrl-C stops for good rather than being treated as a crash.

Startup registration is deliberately the REGISTRY RUN KEY and not a Windows Service:
a service runs in session 0 with no access to the user's audio devices, which for a
voice assistant is the one thing it cannot do without. This runs when the user logs in,
in their session, with their microphone.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from rich.console import Console

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from nimbus.lifecycle import SERVICE  # noqa: E402
from nimbus.resilience import (LOCK, AlreadyRunning, Backoff,  # noqa: E402
                               SingleInstance, supervise)

console = Console()
RUN_KEY = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run"
VALUE = "Nimbus"


def _launch_command() -> str:
    """The exact command Windows should run at login."""
    pyw = Path(sys.executable).with_name("pythonw.exe")     # no console window
    exe = pyw if pyw.exists() else Path(sys.executable)
    return f'"{exe}" "{ROOT / "nimbus_service.py"}" --at-login'


def install() -> int:
    cmd = _launch_command()
    r = subprocess.run(["reg", "add", RUN_KEY, "/v", VALUE, "/t", "REG_SZ",
                        "/d", cmd, "/f"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        console.print(f"[red]could not write the Run key:[/red] {r.stderr.strip()}")
        return 1
    console.print(f"[green]Nimbus will start when you log in.[/green]\n[dim]{cmd}[/dim]")
    console.print("[dim]Per-user, no admin rights, no Windows Service — a service runs "
                  "in session 0 with no microphone.[/dim]")
    return 0


def uninstall() -> int:
    r = subprocess.run(["reg", "delete", RUN_KEY, "/v", VALUE, "/f"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode and "cannot find" not in (r.stderr or "").lower():
        console.print(f"[red]{r.stderr.strip()}[/red]")
        return 1
    console.print("[green]Removed from startup.[/green]")
    return 0


def status() -> int:
    r = subprocess.run(["reg", "query", RUN_KEY, "/v", VALUE],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode == 0:
        line = next((ln.strip() for ln in r.stdout.splitlines() if VALUE in ln), "")
        console.print(f"[green]in startup[/green]  [dim]{line}[/dim]")
    else:
        console.print("[yellow]not in startup[/yellow]  "
                      "[dim]nimbus autostart on[/dim]")

    if LOCK.exists():
        pid = LOCK.read_text(encoding="utf-8").strip()
        alive = SingleInstance._alive(int(pid)) if pid.isdigit() else False
        console.print(f"{'[green]running[/green]' if alive else '[yellow]stale lock[/yellow]'}"
                      f"  [dim]pid {pid}[/dim]")
    else:
        console.print("[yellow]not running[/yellow]")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--uninstall", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--at-login", action="store_true",
                    help="what Windows runs: start in the background, open the window")
    ap.add_argument("--max-restarts", type=int, default=0, help="0 = forever")
    args, passthrough = ap.parse_known_args()

    if args.install:
        return install()
    if args.uninstall:
        return uninstall()
    if args.status:
        return status()
    if args.at_login:
        from nimbus import lifecycle

        up = lifecycle.start()
        lifecycle.open_window()
        return 0 if up else 1

    if os.name != "nt":
        console.print("[dim]Startup registration is Windows-only; supervising anyway.[/dim]")

    lock = SingleInstance(SERVICE)
    try:
        lock.acquire()
    except AlreadyRunning:
        console.print("[yellow]Nimbus is already being looked after.[/yellow]")
        return 1
    console.print("[bold]Supervising Nimbus[/bold] [dim]Ctrl-C to stop for good[/dim]")
    try:
        return supervise([str(ROOT / "nimbus_live.py"), *passthrough],
                         backoff=Backoff(), max_restarts=args.max_restarts)
    finally:
        lock.release()


if __name__ == "__main__":
    sys.exit(main())
