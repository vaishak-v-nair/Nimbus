"""Tell the human when training finishes. They should not have to go looking.

The status file was the wrong interface on its own: a verdict written to a path you
have to remember and type is a verdict nobody sees. This watches that file and, the
moment the run reaches a verdict, does three things that come TO the person:

  1. a popup window they cannot miss
  2. Nimbus says the result out loud, in its own voice
  3. writes VERDICT.txt to the project root, so it is visible in the folder

Runs alongside the training (it only reads a file, costs nothing) and exits once it
has delivered the news.

  .venv\\Scripts\\python.exe scripts\\watch_training.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "data" / "nimbus_dataset" / "TRAINING_STATUS.txt"
VERDICT = ROOT / "VERDICT.txt"


def popup(title: str, body: str) -> None:
    """A MessageBox, not a toast: toasts vanish and get missed overnight."""
    ps = ("Add-Type -AssemblyName System.Windows.Forms;"
          f"[System.Windows.Forms.MessageBox]::Show('{body}','{title}',"
          "'OK','Information')")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                   capture_output=True, timeout=600)


def speak(text: str) -> None:
    """Nimbus's own voice. If TTS is unavailable, fall back to Windows SAPI rather
    than failing silently — the whole point is that the news is heard."""
    try:
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / "scripts"))
        import sounddevice as sd
        from nimbus.speech import load_voice as _load_voice

        render, sr = _load_voice("kokoro:bm_george")
        audio = render(text)
        sd.play(audio, sr)
        sd.wait()
    except Exception:  # noqa: BLE001
        ps = ("Add-Type -AssemblyName System.Speech;"
              "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
              f"$s.Speak('{text}')")
        subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       capture_output=True, timeout=300)


def main() -> int:
    print(f"watching {STATUS.name} for a verdict...", flush=True)
    while True:
        if STATUS.is_file():
            text = STATUS.read_text(encoding="utf-8", errors="replace")
            if "RESULT:" in text or "Aborting" in text or "FAILED" in text:
                break
        time.sleep(60)

    lines = [ln for ln in text.splitlines() if ln.strip()]
    result = next((ln for ln in lines if "RESULT:" in ln), lines[-1])
    passed = "PASS" in result

    summary = "\n".join(lines[-12:])
    VERDICT.write_text(f"NIMBUS TRAINING VERDICT\n{'='*40}\n\n{summary}\n\n"
                       + ("Grounding survived. The adapter is shippable:\n"
                          "  .venv\\Scripts\\python.exe scripts\\finalize_model.py "
                          "--adapter data\\nimbus_dataset\\dpo_adapter\n"
                          if passed else
                          "DO NOT DEPLOY - the tuned model invents facts.\n"
                          "The DPO round did not restore grounding.\n"),
                       encoding="utf-8")

    spoken = ("Training finished. Grounding survived, the model is ready."
              if passed else
              "Training finished, but the model failed the honesty check. "
              "Do not deploy it.")
    print(result, flush=True)
    speak(spoken)
    popup("Nimbus training finished",
          (result.replace("'", "") + "\\n\\nDetails written to VERDICT.txt "
           "in E:\\PA")[:400])
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
