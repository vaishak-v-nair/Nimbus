"""Working ahead must never change what is heard, said or done. Only when.

Nimbus transcribes during a pause, voices a sentence before the reply is finished, and
offers a request only the tools it seems to need. Each is a guess, so what matters is what
happens when the guess is wrong.

Run:  uv run scripts/test_ahead.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
os.environ["NIMBUS_FAKE_AUDIO"] = tempfile.mkdtemp()
os.environ.pop("NIMBUS_NARROW_PACKS", None)
sys.path[:0] = [str(ROOT / "scripts/fixtures/fake_audio"), str(ROOT), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

import nimbus_live as live  # noqa: E402
from nimbus.agent import Agent  # noqa: E402
from nimbus.router import _OPENING, Answer  # noqa: E402
from nimbus.tasks import Task  # noqa: E402
from nimbus.tools import registry  # noqa: E402

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


def listen(pattern: str, ear_s: float = 0.0) -> tuple[str, list[int], int]:
    """Play '#' (speech) and '.' (quiet) frames to a real Ear. -> heard, lengths, total."""
    ear = live.Ear()
    ear.vad = NS(is_speech=lambda f, sr: f[:1] == b"#")
    asked: list[int] = []

    def transcribe(audio):  # noqa: ANN001
        asked.append(len(audio))
        time.sleep(ear_s)
        return f"{len(audio)} samples"
    ahead = live.Ahead(ear, transcribe)
    for c in pattern:
        ear.q.put(c.encode() * (live.FRAME * 2))
    audio = ear.listen()
    return ahead.hear(audio), asked, len(audio)


def main() -> int:
    quiet = "." * live.SILENCE_FRAMES
    print("Transcribing during the silence")
    heard, asked, total = listen("#" * 20 + quiet)
    check(len(asked) == 1 and asked[0] < total, "one utterance is transcribed once, early")
    speech = 20 * live.FRAME
    check(asked[0] >= speech, "and the early copy holds every word")
    heard, asked, total = listen("#" * 20 + "." * 10 + "#" * 20 + quiet)
    check(heard == f"{asked[-1]} samples" and asked[-1] >= 50 * live.FRAME,
          "speaking again after a pause: everything is heard, not just the first half")
    heard, asked, total = listen("#" * 20 + "." * 10 + "#" * 20 + quiet, ear_s=0.2)
    check(heard == f"{asked[-1]} samples" and asked[-1] >= 50 * live.FRAME,
          "also when the first half was still being transcribed")
    heard, asked, total = listen("#" * 20 + "." * 22 + "#" + quiet)
    check(asked[-1] >= 43 * live.FRAME, "one last short word after a long pause is not lost")

    print("\nVoicing the opening early")
    check(_OPENING.match("Pi is 3.14 or so. It goes on")[1] == "Pi is 3.14 or so.",
          "a decimal point does not end a sentence")
    check(_OPENING.match("Pi is 3.14") is None, "nothing is voiced before a sentence is whole")
    whole = "It scatters. Blue light, being shorter, scatters most."
    check(live.spoken_pieces("It scatters.")[0] == live.spoken_pieces(whole)[0],
          "the piece voiced early is the piece spoken first")

    print("\nAction or talk, when the judge is slow")

    def gate(reply: str, verdict: bool, judge_s: float, answer_s: float = 0.0):
        a = Agent.__new__(Agent)
        a.system = a.system_conversation = "s"
        a._memory_context, a._direction, a.history, a.turn_budget_s = "", "", [], 5
        said: list[str] = []
        a.on_opening = said.append

        def answer(msgs, *, task, on_opening=None):  # noqa: ANN001
            time.sleep(answer_s)
            on_opening(reply)
            return Answer(reply, None, 1.0, 1.0, [])

        def judge(_t):  # noqa: ANN001
            time.sleep(judge_s)
            return verdict
        a.router, a._classify_wants_action = NS(answer=answer), judge
        t = time.perf_counter()
        tools, spec = a._gate_and_speculate("tell me something nice", Task.CHAT)
        return tools, spec, said, time.perf_counter() - t

    tools, spec, said, took = gate("You have good taste.", False, 3.0)
    check(spec == "You have good taste." and took < 1.0,
          f"a finished answer is not thrown away for a slow judge ({took:.1f}s)")
    tools, spec, said, _ = gate("ACTION", False, 3.0)
    check(tools and spec is None and not said, "the answerer can say ACTION itself, unheard")
    tools, spec, said, _ = gate("ACTION", False, 0.0, 0.2)
    check(tools and spec is None and not said, "even after the judge said it was only talk")
    tools, spec, _s, _ = gate("Sure!", True, 0.05)
    check(tools and spec is None, "a judge who says ACTION in time still wins")

    print("\nOffering only the tools that seem needed")
    a = Agent.__new__(Agent)
    names = lambda s: {x["function"]["name"] for x in s}  # noqa: E731
    everything = names(registry.openai_schemas(None))
    for said_, tool in (("is it raining out", "get_weather"), ("nudge me at six", "set_reminder"),
                        ("shut the music off", "media_control"), ("trim that clip", "trim_video"),
                        ("click the save button", "click_on"), ("what's the time", "get_time"),
                        ("tell me when the build is done", "watch_for")):
        got = names(a._schemas_for(said_))
        check(tool in got and "cannot_do" in got and len(got) < len(everything),
              f"{said_!r} is offered {tool} ({len(got)} of {len(everything)} tools)")
    check(names(a._schemas_for("zorp the flibber")) == everything, "no idea means every tool")

    offered: list[set] = []

    def chat_with_tools(msgs, tools, **_):  # noqa: ANN001
        offered.append(names(tools))
        call = lambda n, a="{}": NS(id="1", function=NS(name=n, arguments=a))  # noqa: E731
        if len(offered) == 1:
            return [call("cannot_do", '{"what": "that"}')], "", None, 1.0
        if len(offered) == 2:
            return [call("get_weather", '{"place": "Rome"}')], "", None, 1.0
        return [], "It is sunny.", None, 1.0
    ran: list[str] = []
    b = Agent(system="s", use_memory=False, router=NS(
        chat_with_tools=chat_with_tools, models={}, warm_local=lambda: None, tokens_saved=0),
        executor=NS(execute=lambda n, a: (ran.append(n), NS(ok=True, result="x", error=None))[1],
                    awaiting_confirmation=None))
    b._record = lambda *a, **k: None
    out = b.turn("remind me whether Rome is nice")
    check("get_weather" not in offered[0] and offered[1] == everything
          and [r for r in ran if r != "due_reminders"] == ["get_weather"]
          and out.text.startswith("It is sunny."),
          "a wrong guess is offered everything, and the wrong try is never run")

    check(threading.active_count() < 50, "no pile of leftover threads")
    print(f"\n{sum(results)}/{len(results)} working-ahead checks hold")
    return 0 if all(results) else 1


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)          # slow pretend judges are still asleep; do not wait for them
