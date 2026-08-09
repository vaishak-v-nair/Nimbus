"""The fast path, and mostly the cases where it must NOT fire.

Firing correctly is easy. The risk of a keyword shortcut is that it silently does
something to a person's machine because their sentence happened to contain "stop" -
so most of this file is phrasings that LOOK like commands and are not.

The bar: every rule fires on the phrasings people actually use, and nothing fires on
a sentence that is someone talking. When in doubt the model gets the turn, because
the model can ask.

Run:  uv run scripts/test_fastpath.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nimbus.fastpath import ALLOWED_TOOLS, RULES, match  # noqa: E402

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


def fires(text: str, tool: str, **args) -> None:
    r = match(text)
    got = f"{r.tool}{r.args}" if r else "None"
    ok = r is not None and r.tool == tool and all(r.args.get(k) == v for k, v in args.items())
    check(ok, f"{text!r} -> {tool}{args or ''}" + ("" if ok else f"   [got {got}]"))


def silent(text: str) -> None:
    r = match(text)
    check(r is None, f"falls through to the model: {text!r}"
                     + ("" if r is None else f"   [FIRED {r.tool}{r.args}]"))


def main() -> int:
    print("Every rule can only reach a SAFE tool")
    for rule in RULES:
        check(rule.tool in ALLOWED_TOOLS,
              f"{rule.tool} is SAFE-class (a regex may never confirm a delete)")

    print("\nThe commands, in the words people use")
    for t in ("what time is it", "what's the time", "hey nimbus what time is it",
              "what time is it right now", "tell me the time"):
        fires(t, "get_time")
    for t in ("pause", "pause it", "pause the music", "please pause"):
        fires(t, "media_control", action="pause")
    for t in ("next", "skip", "next song", "skip this track"):
        fires(t, "media_control", action="next")
    for t in ("stop", "stop the music", "kill the audio", "shut the music off"):
        fires(t, "media_control", action="stop")
    for t in ("previous", "go back", "last song", "back a track"):
        fires(t, "media_control", action="previous")
    for t in ("louder", "turn it up", "volume up", "crank it up"):
        fires(t, "set_volume", direction="up")
    for t in ("quieter", "turn it down", "volume down"):
        fires(t, "set_volume", direction="down")
    for t in ("take a screenshot", "screenshot", "capture the screen"):
        fires(t, "take_screenshot")

    print("\nunmute is not mute — the substring trap")
    fires("mute", "set_volume", direction="mute")
    fires("be quiet", "set_volume", direction="mute")
    r = match("unmute")
    check(r is not None and r.args.get("direction") != "mute",
          f"'unmute' does NOT mute   [{r.args if r else None}]")

    print("\nTALKING ABOUT a command is not issuing it")
    # Each of these contains a command word. None of them is a command.
    for t in ("why did the music stop",
              "should I pause my subscription",
              "how do I turn the volume up on this thing",
              "what does mute do",
              "I can't find the pause button",
              "did you take a screenshot earlier",
              "can you explain what skip means",
              "I was trying to pause it but nothing happened",
              "tell me about the time you got that wrong"):
        silent(t)

    print("\nA command with an OBJECT belongs to the model, not to a regex")
    # The rules carry fixed arguments and parse nothing out of speech, so anything
    # naming a target must go the long way round.
    for t in ("stop the video export", "pause the download", "skip to the last chapter",
              "turn up the brightness", "take a screenshot and email it to sam",
              "play the latest valorant video", "play some jazz on spotify",
              "mute the tv in the living room"):
        silent(t)

    print("\nAnything conversational, and anything long")
    for t in ("hey how's it going", "what's the weather like", "I love you",
              "so since you are an intelligent AI, how do I make you more human",
              "remind me to stretch in ten minutes", "open spotify",
              "go to sleep", "wake up", "", "   "):
        silent(t)

    print("\nDestructive verbs can never reach the fast path")
    for t in ("delete my notes", "delete everything", "send that email",
              "format the drive", "remove the file", "shut down the computer"):
        silent(t)

    bad = results.count(False)
    print(f"\n{len(results) - bad}/{len(results)} fast-path checks hold")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
