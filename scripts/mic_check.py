"""Is the microphone set correctly? Measure, then say what to change.

Written after two rounds of bad advice from me. First the input was inaudible
(peak 0.008) so I said turn it up; then it was clipping (peak 0.99) and the
recordings became unusable - three Whisper configs produced three unrelated
sentences from the same clip. "Turn it up" and "turn it down" are not instructions,
they are a game of hot and cold.

This measures the two things that matter and names the ONE that is wrong:

  SPEECH PEAK   how loud you actually are. Want 0.3-0.8. Above 0.98 is clipping,
                which destroys the signal - and Whisper does not fail on destroyed
                audio, it invents fluent sentences from it.
  ROOM FLOOR    how loud the room is when nobody speaks. Want under 0.02. A high
                floor is what makes silence decode as "Thank you for watching!".

  uv run scripts/mic_check.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rich.console import Console  # noqa: E402

from smoke_test import SAMPLE_RATE, audio_health  # noqa: E402

console = Console()

GOOD_PEAK = (0.30, 0.80)
GOOD_FLOOR = 0.02


def grab(seconds: float) -> np.ndarray:
    a = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE,
               channels=1, dtype="float32")
    sd.wait()
    return np.asarray(a)[:, 0]


def main() -> int:
    dev = sd.query_devices(kind="input")
    console.print(f"[bold]Input:[/bold] {dev['name']}\n")

    console.print("[bold cyan]Stay quiet for 3 seconds — measuring the room...[/bold cyan]")
    time.sleep(0.4)
    room = audio_health(grab(3.0))
    console.print(f"  room floor {room['floor']:.4f}   peak {room['peak']:.3f}\n")

    console.print("[bold cyan]Now talk normally for 5 seconds — anything at all.[/bold cyan]")
    time.sleep(0.3)
    speech = audio_health(grab(5.0))
    console.print(f"  speech peak {speech['peak']:.3f}   "
                  f"clipped {speech['clipped']*100:.1f}%\n")

    # ONE instruction. Two conflicting suggestions is how this went wrong before.
    if speech["clipped"] > 0.005 or speech["peak"] > 0.95:
        console.print("[bold red]TOO HOT — the signal is clipping.[/bold red]")
        console.print("  Sound settings -> Input -> lower the volume until you speak "
                      "at about half. Whisper invents words from clipped audio; it "
                      "does not simply mishear.")
    elif speech["peak"] < GOOD_PEAK[0]:
        console.print("[bold yellow]TOO QUIET.[/bold yellow]")
        console.print("  Sound settings -> Input -> raise the volume, or move closer. "
                      "Below 0.05 nothing is heard at all.")
    elif room["floor"] > GOOD_FLOOR:
        console.print("[bold yellow]SPEECH IS FINE, THE ROOM IS LOUD.[/bold yellow]")
        console.print("  Silence at this level decodes as phantom text. Lower the "
                      "input a little, or enable noise suppression for this device.")
    else:
        console.print("[bold green]GOOD.[/bold green] Speech in range and a quiet floor "
                      "— transcripts from this input can be trusted.")

    ratio = speech["peak"] / max(room["floor"], 1e-6)
    console.print(f"\n[dim]speech-to-room ratio {ratio:.0f}x  "
                  f"(want peak {GOOD_PEAK[0]}-{GOOD_PEAK[1]}, floor under "
                  f"{GOOD_FLOOR})[/dim]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
