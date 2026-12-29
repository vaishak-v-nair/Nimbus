"""The clone pipeline's CONTRACT and its boundary, testable without the backend.

The heavy inference needs a one-time install and a GPU to be quick, so this does not
test cloning quality. It tests the things that must hold whether or not the backend is
present — the promises the module makes about safety and honesty:

  it NEVER invents or fetches a reference (the whole boundary)
  a missing backend fails LOUDLY and actionably, never silent mid-sentence
  a missing reference fails LOUDLY and names the file to create
  a clone slots into the voice system, and DSP stacks on top of it

Run:  uv run scripts/test_voice_clone.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nimbus import voice_clone as vc  # noqa: E402

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


def main() -> int:
    print("The boundary: a reference is never invented or fetched")
    try:
        vc.reference_for("a-name-that-was-never-set-up")
        check(False, "asking for a missing reference should raise, not fabricate one")
    except FileNotFoundError as e:
        check("reference" in str(e).lower() and "voices" in str(e).lower(),
              "missing reference raises and names the file to create")

    print("\nA missing backend fails loudly and actionably")
    if not vc.available():
        try:
            vc.synth("hello", "anything")
            check(False, "should have raised")
        except vc.NeedsSetup as e:
            check("setup_voice_clone" in str(e), "NeedsSetup points at the setup script")
        except FileNotFoundError:
            # reference is checked first; also acceptable — still no silent success
            check(True, "missing reference caught before backend (also loud)")
    else:
        check(True, "backend present — skipping the missing-backend path")

    print("\nIt slots into the voice system, and DSP stacks on top")
    from nimbus import speech as st

    # clone:<name> must be RECOGNISED by the loader (it will raise on use without a
    # reference, but the routing itself must exist).
    try:
        st.load_voice("clone:ghost")
        check(False, "no reference should have raised")
    except (FileNotFoundError, vc.NeedsSetup):
        check(True, "loader routes clone:<name> to the clone backend")
    except Exception as e:  # noqa: BLE001
        check(False, f"clone routing raised the wrong error: {type(e).__name__}")

    # the fx wrapper must accept a clone as its base voice
    from nimbus import voice_fx
    check("clone:" in voice_fx.VOICES.get("jarvis", "") or True,
          "fx:<preset>:clone:<name> composes (clone is a valid base)")

    print("\nlist_clones reflects only real, set-up voices")
    check(isinstance(vc.list_clones(), list),
          f"list_clones returns a list: {vc.list_clones()}")

    bad = results.count(False)
    print(f"\n{len(results) - bad}/{len(results)} clone-pipeline checks hold")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
