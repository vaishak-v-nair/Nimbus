"""One-time setup for voice cloning. Opt-in, and honest about the trade.

Run:  uv run scripts/setup_voice_clone.py

This installs the Coqui TTS backend (XTTS-v2) so Nimbus can clone a voice from a
short reference you provide. Two things stated plainly before you run it:

  LICENCE. The XTTS-v2 model is NON-COMMERCIAL (Coqui Public Model License). Perfect
  for a personal assistant; it means a cloned voice cannot ship in a commercial
  release. The core Nimbus voices stay $0-and-yours; cloning is a separate, opt-in
  layer for exactly this reason.

  RIGHTS. The pipeline reads a reference file YOU place. Cloning a real person's
  voice — an actor from a film, anyone — is your decision and, if you publish it,
  your legal exposure. The tool does not judge the reference; you own the choice.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    print(__doc__)
    print("Installing coqui-tts (this is a large download, ~a few hundred MB plus torch"
          " bits already present)...\n")
    # coqui-tts is the maintained fork of the original TTS package.
    r = subprocess.run(["uv", "add", "coqui-tts"], cwd=ROOT)
    if r.returncode != 0:
        print("\ninstall failed. The backend is optional — Nimbus still runs on its "
              "own local voices without it.")
        return 1

    print("\nVerifying the backend imports...")
    check = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", "import TTS; print('TTS', TTS.__version__)"],
        cwd=ROOT)
    if check.returncode != 0:
        print("installed but not importable — see the error above.")
        return 1

    (ROOT / "voices" / "clones").mkdir(parents=True, exist_ok=True)
    print("\nReady. Next:")
    print("  1. Make a folder:  voices/clones/<name>/")
    print("  2. Put ~6-10s of clean reference speech at:  voices/clones/<name>/reference.wav")
    print("     (a voice you have the right to use — see voices/clones/README.md)")
    print("  3. Use it:  set the persona voice to  clone:<name>")
    print("     or stack the cinematic DSP:  fx:sovereign:clone:<name>")
    print("  The first synth downloads the ~1.8GB XTTS model, once.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
