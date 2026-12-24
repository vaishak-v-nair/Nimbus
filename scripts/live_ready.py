"""Is Nimbus Live actually ready to talk to? Everything the loop needs, checked.

Written because "it's not precise and it's not responding properly" turned out to have
a structural cause — the mic gate was calling a bare LLM with no tools, no memory and
no agent loop, so anyone testing through it was talking to a stripped-down Nimbus. The
lesson generalises: the live path has a dozen preconditions and, until now, the only
way to discover a missing one was to start talking and notice something felt wrong.

Every check here corresponds to a way the loop degrades QUIETLY rather than loudly.
A missing microphone is obvious. A wake word that never fires, a persona with no voice
file, or an agent with no tools attached are not.

  uv run scripts/live_ready.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

console = Console()
rows: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "", *, fatal: bool = True) -> bool:
    rows.append((name, ok, detail if ok else f"[{'red' if fatal else 'yellow'}]{detail}[/]"))
    return ok


def main() -> int:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)

    fatal = 0

    # ---- ears -----------------------------------------------------------
    try:
        import sounddevice as sd

        ins = [d for d in sd.query_devices() if d["max_input_channels"] > 0]
        outs = [d for d in sd.query_devices() if d["max_output_channels"] > 0]
        default_in = sd.query_devices(kind="input")["name"]
        fatal += not check("microphone", bool(ins), f"{len(ins)} inputs · {default_in[:34]}")
        fatal += not check("speakers", bool(outs), f"{len(outs)} outputs")
    except Exception as e:  # noqa: BLE001
        fatal += not check("audio devices", False, str(e)[:50])

    try:
        import webrtcvad  # noqa: F401
        from nimbus.listen import Endpointer

        Endpointer()
        check("voice activity detection", True, "webrtcvad, endpoints on silence")
    except Exception as e:  # noqa: BLE001
        fatal += not check("voice activity detection", False, str(e)[:50])

    # ---- speech ---------------------------------------------------------
    from nimbus.agent import load_persona

    prompt, voice = load_persona()
    if "kokoro:" in voice:
        from nimbus import assets
        have = assets.voice_ready()
    else:
        have = (ROOT / "models" / f"{voice}.onnx").is_file() or voice.startswith("clone:")
    fatal += not check("voice model", have, voice if have else f"missing files for {voice}")

    try:
        import smoke_test as st

        model = st.STT_MODEL
        check("speech to text", True, f"faster-whisper {model}")
        _ = st.SAMPLE_RATE
    except Exception as e:  # noqa: BLE001
        fatal += not check("speech to text", False, str(e)[:50])

    # ---- brain ----------------------------------------------------------
    try:
        from nimbus.router import Router

        r = Router()
        keys = [p for p in r.caps["providers"] if r.available(p)]
        fatal += not check("providers", bool(keys), ", ".join(keys) or "no keys in .env")

        empty = [t for t in r.models["routes"] if not r.models["routes"][t]]
        check("routes", not empty, "every task class has candidates" if not empty
              else f"empty: {', '.join(empty)}")
    except Exception as e:  # noqa: BLE001
        fatal += not check("router", False, str(e)[:50])

    try:
        from nimbus.tools import registry

        n, packs = len(registry.all()), registry.packs()
        fatal += not check("tools", n > 0, f"{n} across {len(packs)}: {', '.join(packs)}")
    except Exception as e:  # noqa: BLE001
        fatal += not check("tools", False, str(e)[:50])

    # ---- the things that fail SILENTLY ----------------------------------
    try:
        from nimbus.wake import detect

        w = detect("Hey Nimbus, what's the weather")
        fatal += not check("wake word", w.woke and w.remainder.startswith("what"),
                           f"'Hey Nimbus' wakes, passes through {w.remainder[:24]!r}")
    except Exception as e:  # noqa: BLE001
        fatal += not check("wake word", False, str(e)[:50])

    try:
        from nimbus.agent import Agent

        n_tools = len(Agent._WANTS_TOOL.findall("open spotify and remind me at six"))
        check("action gate", n_tools > 0, "opens on an action phrase")
    except Exception as e:  # noqa: BLE001
        fatal += not check("action gate", False, str(e)[:50])

    try:
        from nimbus.memory import Memory

        m = Memory()
        facts = m.core_facts()
        check("memory", True, f"{len(facts)} core facts remembered", fatal=False)
        m.db.close()
    except Exception as e:  # noqa: BLE001
        check("memory", False, str(e)[:50], fatal=False)

    try:
        from nimbus.resilience import LOCK, SingleInstance, due_reminders_on_boot

        running = LOCK.exists()
        check("single instance", True,
              "another Nimbus is running — it will refuse to start" if running
              else "no other instance", fatal=False)
        check("reminders", True, f"{len(due_reminders_on_boot())} overdue on boot",
              fatal=False)
    except Exception as e:  # noqa: BLE001
        check("resilience", False, str(e)[:50], fatal=False)

    # ---- optional, reported so their absence is a choice not a surprise --
    check("vocal affect", os.environ.get("NIMBUS_AFFECT") == "1",
          "on" if os.environ.get("NIMBUS_AFFECT") == "1" else "off (NIMBUS_AFFECT=1)",
          fatal=False)
    check("code workspace", bool(os.environ.get("NIMBUS_WORKSPACE")),
          os.environ.get("NIMBUS_WORKSPACE", "unset — file/shell tools inert"),
          fatal=False)
    check("media workspace", bool(os.environ.get("NIMBUS_MEDIA")),
          os.environ.get("NIMBUS_MEDIA", "unset — video tools inert"), fatal=False)

    t = Table(title="Nimbus Live — readiness")
    t.add_column("component"); t.add_column("", justify="center"); t.add_column("detail",
                                                                                overflow="fold")
    for name, ok, detail in rows:
        t.add_row(name, "[green]OK[/green]" if ok else "[red]--[/red]", detail)
    console.print(t)

    if fatal:
        console.print(f"\n[red bold]{fatal} blocking problem(s)[/red bold] — "
                      f"Nimbus Live will not work properly until these are fixed.")
        return 1
    console.print("\n[green bold]Ready.[/green bold]  [dim]uv run nimbus_live.py — "
                  'say "Hey Nimbus". It stays awake 25s after replying.[/dim]')
    return 0


if __name__ == "__main__":
    sys.exit(main())
