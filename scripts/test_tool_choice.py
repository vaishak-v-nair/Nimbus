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
     "it cannot close its own interface — say so rather than adjusting the volume"),
    ("minimise all my windows", {"window_action"}, "the hands pack controls windows"),
    ("send an email to priya", {"cannot_do"}, "no email tool"),
    ("what's the weather in Bengaluru", {"get_weather"}, "a real tool exists"),
    ("remind me to call the bank at six", {"set_reminder"}, "a real tool exists"),
    ("pause the music", {"media_control"}, "exactly what media_control is for"),
    ("open the calculator and work out 12 times 8", {"do_task"},
     "two or more actions in an app is one whole job"),
    ("open notepad and write a shopping list with milk and eggs", {"do_task"},
     "several steps, so not open_app alone"),
    ("open the calculator", {"open_app"}, "a single open stays a single open"),
]


class _Ran:
    """What the executor would have handed back, without anything happening."""

    ok, error = True, None

    def __init__(self, result):
        self.result = result


def offline_routing() -> None:
    """The plumbing between a right choice and the person hearing about it.

    Diagnosed 2026-12-22: the models chose correctly nearly every time. The turns were
    lost on a stalled provider, a fallback that rejected the conversation, a request
    that never reached the tools, and an apology for work already done.
    """
    import time
    from types import SimpleNamespace as NS

    from nimbus.agent import Agent
    from nimbus.deadline import budget
    from nimbus.router import Choice, NoProviderAvailable, Router
    from nimbus.tasks import Task

    print("\nRequests it cannot fulfil still reach the tools")
    for u in ("send an email to priya", "send him a message", "reply to that email"):
        check(bool(Agent._WANTS_TOOL.search(u)), f"gate opens for {u!r}")
    for u in ("I got an email from my boss", "she sent me flowers"):
        check(not Agent._WANTS_TOOL.search(u), f"stays shut for {u!r}")

    print("\nA judge that says nothing has not said 'just talking'")
    judge = Agent(system="", use_memory=False)
    judge._gate = {}
    judge.router.available = lambda _p: True
    judge.router.ledger = NS(has_headroom=lambda *a: True)

    def verdicts(*words):
        left = list(words)
        judge.router._timed_client = lambda _p: NS(chat=NS(completions=NS(
            create=lambda **_k: NS(choices=[NS(message=NS(
                content=left.pop(0) if left else ""))]))))
        return judge._classify_wants_action("email the report to Sam")

    check(verdicts("") is True, "every judge silent: tools stay available")
    check(verdicts("", "TALK") is False, "one silent: the next judge decides")
    check(verdicts("ACTION") is True, "a real verdict is believed")

    print("\nA fallback can take over halfway through a turn")
    history = [{"role": "user", "content": "open my email"},
               {"role": "assistant", "content": None, "tool_calls": [
                   {"id": "c1", "type": "function",
                    "function": {"name": "open_app", "arguments": "{}"}}]},
               {"role": "tool", "tool_call_id": "c1", "content": "opened"}]
    google = Router._messages_for("google_ai_studio", history)
    check("thought_signature" in str(google[1]["tool_calls"][0].get("extra_content")),
          "Google gets a signature on calls another model made")
    check("extra_content" not in str(history), "the original conversation is untouched")
    check(Router._messages_for("groq", history) is history, "nobody else sees it")

    print("\nOne stalled provider does not cost the whole turn")
    router = Router()
    router.ledger = NS(record=lambda *a, **k: None, mark_exhausted=lambda *a, **k: None)
    router.models = {**router.models, "failover_after_s": 0.3}
    router.eligible = lambda task, attempts: [
        Choice("groq", "stalled", task, "", ""), Choice("openrouter", "healthy", task, "", "")]

    class Talked(Exception):
        body = {"error": {"code": "tool_use_failed",
                          "failed_generation": "Which song would you like?"}}

    def create(model, **_kw):
        if model == "stalled":
            time.sleep(3)
        if model == "slowish":
            time.sleep(0.6)
        if model == "talked":
            raise Talked("400")
        if model == "empty":
            return NS(choices=[NS(message=NS(tool_calls=None, content=""))])
        return NS(choices=[NS(message=NS(tool_calls=["call"], content=""))])

    router._timed_client = lambda _p: NS(chat=NS(completions=NS(create=create)))
    t0 = time.perf_counter()
    with budget(12, reserve_s=2.5):
        calls, _said, choice, _ms = router.chat_with_tools(
            [{"role": "user", "content": "hi"}], [], task=Task.CHAT)
    took = time.perf_counter() - t0
    check(choice.model == "healthy" and calls == ["call"] and took < 2,
          f"moved on to the healthy one in {took:.1f}s")

    def race(*models):
        router.eligible = lambda task, attempts: [
            Choice("groq", m, task, "", "") for m in models]
        with budget(12, reserve_s=2.5):
            return router.chat_with_tools([{"role": "user", "content": "hi"}], [],
                                          task=Task.CHAT)

    check(race("slowish", "stalled")[2].model == "slowish",
          "a slow answer still wins if it arrives first")
    check(race("empty", "healthy")[2].model == "healthy",
          "an empty reply is not an answer")
    check(race("talked", "healthy")[0] == ["call"],
          "a model that talked instead of acting is passed over")
    calls, said, _c, _ms = race("talked", "empty")
    check(not calls and said == "Which song would you like?",
          "but its words beat an apology when nobody acts")

    print("\nIt never apologises for something it did")
    agent = Agent(system="", use_memory=False)
    agent.executor.execute = lambda name, args: _Ran(
        [] if name == "due_reminders" else "opened gmail.com")
    replies = [([NS(id="c1", function=NS(name="open_app",
                                         arguments='{"name": "gmail.com"}'))],
                "", Choice("groq", "m", Task.CHAT, "", ""), 1.0)]

    def one_then_down(*_a, **_k):
        if replies:
            return replies.pop()
        raise NoProviderAvailable("all down")

    agent.router.chat_with_tools = one_then_down
    said = agent.turn("open my email").text
    check(said == "Opened gmail.com.", f"action ran, then every provider died: {said!r}")
    said = agent.turn("open my email").text
    check("try me again" in said.lower(), "nothing ran: it still says so")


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

    import os

    os.environ["NIMBUS_TRACE"] = "0"
    offline_routing()

    if not args.live:
        bad = results.count(False)
        print(f"\n{len(results) - bad}/{len(results)} offline checks hold")
        print("[dim]Run with --live to see which tool a real model actually picks.[/dim]")
        return 1 if bad else 0

    # ---- the real question: what does a model actually choose? -------------
    print("\nLive tool selection")
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=True)
    from nimbus.agent import Agent, load_persona

    prompt, _ = load_persona()
    agent = Agent(system=prompt, use_memory=False)
    # Record the choice; do not carry it out. This used to open real apps and leave a
    # real "call the bank" reminder behind on every run.
    agent.executor.execute = lambda name, args: _Ran(
        [] if name == "due_reminders" else "done")

    for utterance, want, why in CASES:
        agent.history.clear()
        try:
            res = agent.turn(utterance)
        except Exception as e:  # noqa: BLE001
            check(False, f"{utterance!r} raised {type(e).__name__}")
            continue
        got = [s.tool for s in res.steps]
        first = got[0] if got else f"(none) {res.text[:80]!r}"
        ok = bool(got) and got[0] in want
        check(ok, f"{utterance!r} -> {first}"
                  + ("" if ok else f"   [want one of {sorted(want)} — {why}]"))

    bad = results.count(False)
    print(f"\n{len(results) - bad}/{len(results)} checks hold")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
