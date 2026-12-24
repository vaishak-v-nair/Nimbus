"""Who may talk to a server on 127.0.0.1. Shared by the window's data and setup.

Binding to localhost keeps the NETWORK out. It does not keep the BROWSER out: any page
open in any tab can send a request to http://127.0.0.1:8787, from this machine, as this
user. The HUD server answered those with `Access-Control-Allow-Origin: *`, so a website
could have read everything the person had said to Nimbus. Nothing did, as far as anyone
knows, and nothing would have shown it.

Three checks, each for a different way in:

  Host             a name that is not this machine means DNS rebinding: an attacker's
                   domain re-pointed at 127.0.0.1, which makes the request "same-origin"
  Origin           a page asking from anywhere but our own window is refused
  Sec-Fetch-Site   <img>/<script> tags send no Origin, but browsers do say cross-site

A program that is not a browser sends neither Origin nor Sec-Fetch-Site and is let in:
it already runs as this user and can read the databases straight off the disk.
"""

from __future__ import annotations

from collections.abc import Mapping

LOCAL = ("127.0.0.1", "localhost")

# The desktop window. Tauri 1 serves it from https://tauri.localhost on Windows; 1430 is
# its dev server and 8788 is scripts/hud_preview.py.
WINDOW = frozenset({"https://tauri.localhost", "tauri://localhost"}
                   | {f"http://{h}:{p}" for h in LOCAL for p in (1430, 8788)})


def own(port: int) -> frozenset[str]:
    """The origins of a page served from this very port."""
    return frozenset(f"http://{h}:{port}" for h in LOCAL)


def allowed(headers: Mapping[str, str], port: int, origins: frozenset[str]) -> bool:
    if (headers.get("Host") or "").lower() not in {f"{h}:{port}" for h in LOCAL}:
        return False
    origin = headers.get("Origin")
    if origin is not None:
        return origin.lower() in origins
    return headers.get("Sec-Fetch-Site", "none") in ("none", "same-origin")
