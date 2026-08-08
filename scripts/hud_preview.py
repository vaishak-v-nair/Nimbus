"""See the HUD without building it. Serves the real UI against a fake Nimbus.

The Tauri window needs Rust to compile, which takes minutes on a first build. The
INTERFACE is HTML, so it can be judged in a browser in seconds — and judging it early
is the point of having built it as HTML rather than Dart.

What you lose in the browser: the acrylic blur, always-on-top, click-through, and the
frameless glass edge. Those are the Rust half. Everything else — layout, weather
states, the dials, the expanding instrument, the ledger — is exactly what ships.

  uv run scripts/hud_preview.py            cycle through the states
  uv run scripts/hud_preview.py --static    hold one frame
"""

from __future__ import annotations

import argparse
import http.server
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.hud_server import hud  # noqa: E402

# A believable minute of use, so the UI is judged against real shapes rather than
# lorem ipsum. Every value here has actually occurred in this project.
SCRIPT = [
    (2.5, dict(status="idle", said="", heard="", tools=[], latency_ms=0.0,
               awake=False, provider="", model="", failover_depth=None)),
    (1.6, dict(status="listening", awake=True)),
    (1.1, dict(status="thinking", heard="what's the weather in Bengaluru")),
    (3.4, dict(status="speaking", said="Twenty-six degrees and overcast.",
               provider="groq", model="llama-3.1-8b-instant", failover_depth=0,
               latency_ms=810.0, tools=["get_weather"])),
    (2.0, dict(status="idle", awake=True)),
    (1.3, dict(status="listening")),
    (1.0, dict(status="thinking", heard="trim the first ten seconds off that clip",
               said="", tools=[])),
    (3.6, dict(status="speaking", said="Done — clip-trimmed.mp4, 2.1 megabytes.",
               provider="ollama_cloud", model="gemma4:31b", failover_depth=2,
               latency_ms=2380.0, tools=["trim_video"])),
    (2.4, dict(status="offline", said="", heard="", awake=False,
               provider="", model="", failover_depth=None, latency_ms=0.0)),
]


def serve_ui(port: int = 8788) -> None:
    root = ROOT / "hud" / "src"

    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(root), **kw)

        def log_message(self, *a):
            pass

    threading.Thread(
        target=http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever,
        daemon=True).start()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--static", action="store_true", help="hold one frame")
    args = ap.parse_args()

    data_port = hud.start()
    serve_ui(8788)
    url = "http://127.0.0.1:8788/index.html"
    print(f"HUD data : 127.0.0.1:{data_port}")
    print(f"HUD UI   : {url}")
    print("\nThe browser shows the real interface. It cannot show the acrylic blur,")
    print("always-on-top or click-through — those are the Rust half.")
    print("Click the $0.00 to open the instrument panel.\n")
    webbrowser.open(url)

    if args.static:
        hud.set(**SCRIPT[3][1])
        print("holding 'speaking'. Ctrl-C to stop.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            return 0

    print("cycling through states — Ctrl-C to stop")
    try:
        while True:
            for hold, fields in SCRIPT:
                hud.set(**fields)
                print(f"  {fields.get('status', '?'):<10} "
                      f"{(fields.get('said') or fields.get('heard') or '')[:46]}")
                time.sleep(hold)
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        hud.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
