"""The HUD server: it serves the right data, and it is not reachable from the network.

The second half matters more. This endpoint carries what the user just said out loud —
Class L data by the design doc — so "bound to localhost" has to be a tested property,
not an intention in a comment.

Run:  uv run scripts/test_hud_server.py
"""

from __future__ import annotations

import json
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.hud_server import WEATHER, Hud  # noqa: E402

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


def get(port: int, path: str, host: str = "127.0.0.1", timeout: float = 5) -> dict:
    with urllib.request.urlopen(f"http://{host}:{port}{path}", timeout=timeout) as r:
        return json.loads(r.read())


def main() -> int:
    hud = Hud()
    port = hud.start(port=0)          # let the OS pick, so a running Nimbus is no problem
    print(f"serving on 127.0.0.1:{port}\n")

    try:
        # ---- it serves what the HUD needs --------------------------------
        print("Endpoints")
        s = get(port, "/state")
        check(s["status"] == "idle" and s["weather"] == "clear",
              f"/state idle → weather {s['weather']}")
        check("heard" in s and "provider" in s and "tools" in s,
              "/state carries heard, route and tools")

        led = get(port, "/ledger")
        check(led["cost"] == 0.0 and led["paid_calls"] == 0,
              f"/ledger is zero: ${led['cost']} · {led['calls']} calls · "
              f"{len(led['providers'])} providers")

        rec = get(port, "/recent")
        check(isinstance(rec.get("turns"), list),
              f"/recent returns {len(rec.get('turns', []))} turns from traces.db")

        check(get(port, "/")["nimbus"] == "hud", "/ describes itself")

        # ---- live updates ------------------------------------------------
        print("\nLive state")
        hud.set(status="listening", heard="hey nimbus what's the weather")
        s = get(port, "/state")
        check(s["status"] == "listening" and s["heard"].startswith("hey nimbus"),
              f"reflects a write immediately: {s['status']}")
        check(s["weather"] == "gathering",
              f"status maps to the product's own metaphor: {s['weather']}")

        hud.set(status="acting", provider="groq", model="llama-3.1-8b-instant",
                failover_depth=0, latency_ms=810.0, tools=["get_weather"])
        s = get(port, "/state")
        check(s["provider"] == "groq" and s["tools"] == ["get_weather"],
              "route and tools reach the HUD")
        check(s["latency_ms"] == 810.0 and s["budget_ms"] == 2000.0,
              "latency carries its budget, so the bar has a scale")

        hud.set(status="offline")
        check(get(port, "/weather")["weather"] == "fog",
              "offline reads as fog — unsure, in the product's language")

        # every status must map to a weather word, or the HUD draws nothing
        for st in ("idle", "listening", "thinking", "acting", "speaking",
                   "offline", "error"):
            check(st in WEATHER, f"'{st}' has a weather state")

        # ---- age, so a frozen HUD is visible ------------------------------
        s = get(port, "/state")
        check("age_s" in s and s["age_s"] >= 0,
              f"state carries its age ({s['age_s']}s) so a stale window is detectable")

        # ---- CLASS L: not reachable from the network ----------------------
        print("\nNot reachable from the network")
        lan = None
        try:
            probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            probe.connect(("8.8.8.8", 80))
            lan = probe.getsockname()[0]
            probe.close()
        except Exception:  # noqa: BLE001
            pass

        if lan and not lan.startswith("127."):
            try:
                get(port, "/state", host=lan, timeout=3)
                check(False, f"REACHABLE on {lan} — Class L data is exposed to the LAN")
            except (urllib.error.URLError, OSError, TimeoutError):
                check(True, f"refuses connections on the LAN address ({lan})")
        else:
            print("[dim]  no LAN address to probe — skipped[/dim]")

        # ---- CLASS L: not readable by a website open in the browser -------
        print("\nNot readable by a website")

        def ask(headers: dict) -> tuple[int, str | None]:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/recent", headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=5) as r:
                    return r.status, r.headers.get("Access-Control-Allow-Origin")
            except urllib.error.HTTPError as e:
                return e.code, e.headers.get("Access-Control-Allow-Origin")

        for name, h in {
            "a page on the internet": {"Origin": "https://example.com"},
            "a sandboxed or file page": {"Origin": "null"},
            "a lookalike of the window": {"Origin": "https://tauri.localhost.example.com"},
            "a domain re-pointed at this PC": {"Host": f"example.com:{port}"},
            "a hidden <script> tag": {"Sec-Fetch-Site": "cross-site"},
        }.items():
            check(ask(h) == (403, None), f"refuses {name}")
        window = "https://tauri.localhost"
        check(ask({"Origin": window, "Sec-Fetch-Site": "cross-site"}) == (200, window),
              "still answers Nimbus's own window")

        srv = hud._server
        check(srv is not None and srv.server_address[0] == "127.0.0.1",
              f"bound to {srv.server_address[0]}, never 0.0.0.0")

        # ---- the port file the window looks for ---------------------------
        pf = ROOT / "data" / "hud_port"
        check(pf.is_file() and pf.read_text(encoding="utf-8").strip() == str(port),
              f"writes its port to {pf.name} so the window can find it")

        try:
            get(port, "/nope")
            check(False, "unknown paths 404 rather than crash")
        except urllib.error.HTTPError as e:
            check(e.code == 404, "unknown paths 404 rather than crash")

    finally:
        hud.stop()

    # ---- and it stops ----------------------------------------------------
    try:
        get(port, "/state", timeout=2)
        check(False, "still serving after stop()")
    except Exception:  # noqa: BLE001
        check(True, "stops cleanly")

    bad = results.count(False)
    print(f"\n{len(results) - bad}/{len(results)} HUD server checks hold")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
