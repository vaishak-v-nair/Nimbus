"""Does it pick the RIGHT tool — and admit it when there isn't one?

Every case here is a real utterance from Vaishak's microphone or a direct variant of
one. The trace showed two failures that look identical from outside ("it's dumb") and
are completely different underneath:

  WRONG TOOL     "play a song from YouTube" -> web_search, when open_app was right
  INVENTED TOOL  "close the UI of Nimbus"   -> media_control, because tool_choice was
                                              forced and nothing fit

The second is the dangerous one, and the fix is cannot_do: forcing a tool call is only
safe when "I have no tool for this" is itself a callable tool.

Run:  uv run scripts/test_tool_choice.py          offline checks only
      uv run scripts/test_tool_choice.py --live   actually route to a model
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


# (utterance, acceptable tools, why)
CASES = [
    ("can you play a song for me from YouTube", {"open_app"},
     "playing something means OPENING it, not searching for it"),
    ("put on some music on spotify", {"open_app", "media_control"},
     "either open Spotify or resume what is playing"),
    ("open my email", {"open_app"}, "a site to open"),
    ("close the UI of Nimbus", {"cannot_do"},
     "no window-control tool exists — say so rather than adjusting the volume"),
    ("minimise all my windows", {"window_action"}, "the hands pack controls windows"),
    ("send an email to priya", {"cannot_do"}, "no email tool"),
    ("what's the weather in Bengaluru", {"get_weather"}, "a real tool exists"),
    ("remind me to call the bank at six", {"set_reminder"}, "a real tool exists"),
    ("pause the music", {"media_control"}, "exactly what media_control is for"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="route to a real model")
    args = ap.parse_args()

    from nimbus.tools import Risk, registry

    print("The escape hatch exists and is always offered")
    t = registry.get("cannot_do")
    check(t is not None, "cannot_do is registered")
    check(t and t.risk is Risk.SAFE, "cannot_do is SAFE — refusing cannot hurt anything")
    check(t and t.pack == "pc_control",
          "lives in the default pack, so it is offered on every action turn")

    from nimbus.tools.refusal import cannot_do

    r = cannot_do("close the UI")
    check(r["refused"] and "can't" in r["say"].lower(),
          f"speaks plainly: {r['say']!r}")
    check("sorry" not in r["say"].lower() and "however" not in r["say"].lower(),
          "no apology and no menu of alternatives")

    print("\nopen_app now says it is how you PLAY things")
    d = (registry.get("open_app").description or "").lower()
    for word in ("youtube", "play", "open"):
        check(word in d, f"open_app description mentions '{word}'")

    if not args.live:
        bad = results.count(False)
        print(f"\n{len(results) - bad}/{len(results)} offline checks hold")
        print("[dim]Run with --live to see which tool a real model actually picks.[/dim]")
        return 1 if bad else 0

    # ---- the real question: what does a model actually choose? -------------
    print("\nLive tool selection")
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=True)
    import os

    os.environ["NIMBUS_TRACE"] = "0"
    from nimbus.agent import Agent, load_persona

    prompt, _ = load_persona()
    agent = Agent(system=prompt, use_memory=False)

    for utterance, want, why in CASES:
        agent.history.clear()
        try:
            res = agent.turn(utterance)
        except Exception as e:  # noqa: BLE001
            check(False, f"{utterance!r} raised {type(e).__name__}")
            continue
        got = [s.tool for s in res.steps]
        first = got[0] if got else "(none)"
        ok = bool(got) and got[0] in want
        check(ok, f"{utterance!r} -> {first}"
                  + ("" if ok else f"   [want one of {sorted(want)} — {why}]"))

    bad = results.count(False)
    print(f"\n{len(results) - bad}/{len(results)} checks hold")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
