"""The agent loop — what turns a command parser into an assistant.

Two things were missing, and together they are most of the gap to "feels intelligent":

  MEMORY      Every utterance was standalone. Ask "what's the weather in Bengaluru?"
              then "what about tomorrow?" and the second question meant nothing, because
              nothing carried over. Conversation history fixes referring back - "it",
              "that one", "do it again" - which is most of how people actually speak.

  MULTI-STEP  It called one tool and stopped. Real requests chain: "if it's raining
              tomorrow, remind me to take an umbrella" needs weather THEN a reminder,
              with the second decision depending on the first answer.

Bounded on purpose. `max_steps` caps the chain so a confused model cannot spin, and
history is trimmed every turn so cost per exchange stays FLAT - the property the whole
$0 thesis rests on (P5). An assistant that gets more expensive the longer you talk to it
is not an assistant you keep.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any

from .compress import count_tokens, trim_history
from .deadline import budget
from .deadline import current as current_deadline
from .fastpath import match as fast_match
from .router import Choice, NoProviderAvailable, Router
from .tasks import Task, classify
from .tools import ConfirmationRequired, Executor, registry
from .traces import Traces, Turn, failover_depth
from .work import Done, Verdict, verify

log = logging.getLogger("nimbus.agent")

# Tool results that are Class L (design doc, component 6): note bodies, reminders, file
# paths. These never re-enter a hosted prompt; the agent stops and answers locally.
LOCAL_ONLY = {"search_notes", "search_brain", "list_reminders", "find_file", "list_windows"}

# Explicit separator between the conversational half of the prompt and the tool half.
# The first version split on the literal string "You have tools"; rewording TOOLS_BLOCK
# silently broke the split and leaked tool vocabulary straight back into conversation
# mode - the exact bug the split existed to prevent.
TOOL_MARKER = "<<<TOOLS>>>"

def shares_memory() -> bool:
    """May the few remembered facts that fit a question be sent along with it?

    They make answers personal, and they do leave this PC when the model is online. That
    is the person's decision: the setup page asks, and NIMBUS_SHARE_MEMORY=0 is "no".
    """
    import os

    return os.environ.get("NIMBUS_SHARE_MEMORY", "1") != "0"


def load_persona(name: str | None = None) -> tuple[str, str]:
    """Build the system prompt from config/personas.yaml. Returns (prompt, tts_voice).

    Personality lives in config, not in code, so it can be A/B'd by ear rather than
    argued about in the abstract - which is the only way anyone has ever chosen a voice.
    """
    import os
    from pathlib import Path

    import yaml

    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config/personas.yaml").read_text())
    key = name or os.environ.get("NIMBUS_PERSONA") or cfg.get("default", "cloud")
    p = cfg["personas"].get(key) or cfg["personas"][cfg["default"]]
    lang = LANGS.get(os.environ.get("NIMBUS_LANG", "en").lower())
    voice = os.environ.get("NIMBUS_VOICE") or p.get("voice", "kokoro:bm_george")
    tongue = ""
    if lang:
        # Speak the person's language. Frontier models already do Hindi, Malayalam and
        # Tamil well; the gap in Indian-language voice assistants was never the brain,
        # it was ears and mouth. Mixed speech ("Hinglish") is answered in kind.
        name, lang_voice = lang
        tongue = (f"\n\nLANGUAGE: the person speaks {name}, often mixed with English. "
                  f"Reply in {name} written in its own script, matching how they mix "
                  f"in English words. Keep tool arguments in English.")
        voice = os.environ.get("NIMBUS_VOICE") or lang_voice or voice
    return (f"{p['prompt'].strip()}\n\n{cfg.get('behaviour', '').strip()}\n\n"
            f"{cfg['universal'].strip()}\n\n{TOOLS_BLOCK}{tongue}",
            voice)


# NIMBUS_LANG -> (language name, local voice). A voice of None keeps the persona voice:
# Kokoro ships Hindi; for the others the persona voice reads English words and a
# matching Piper voice is the next step (models are ~60MB each, all local).
LANGS = {
    "hi": ("Hindi", "kokoro:hm_omega@hi"),
    "ml": ("Malayalam", None),
    "ta": ("Tamil", None),
    "te": ("Telugu", None),
    "kn": ("Kannada", None),
    "bn": ("Bengali", None),
    "mr": ("Marathi", None),
}


# CONVERSATION FIRST. The previous version commanded "use tools rather than guessing"
# and attached all 20 schemas to every single turn. The result was an assistant that
# never tried to understand anything: "yes, I was asking about that" fetched the
# weather; "you are hallucinating too much" filed a note; a remark about self-directed
# learning became a web search for study tips.
#
# It is a 70B model. It can hold a conversation and it knows who Alan Turing was. The
# scaffolding was making it stupider than it is - exactly the failure Cherny describes,
# and measurable here: the minimal-prompt run scored 92.5% on tool calling against
# 97.5%, and I took the five points at the cost of comprehension.
# This block is attached ONLY when the gate decided the person wants something done.
# It must therefore be ACTION-POSITIVE. The previous wording ("most turns need none")
# was written for every turn and made the assistant tool-shy: measured on a 100-utterance
# corpus, action recall fell to 25% - ask it to do something and it worked one time in
# four. Conversation mode is handled by a separate prompt that never mentions tools, so
# this one no longer has to hedge.
TOOLS_BLOCK = (
    "The person wants something DONE, or wants a fact that changes. Call the right tool - "
    "do not describe it, do not ask permission, just call it.\n"
    "- open / play / pause / skip / volume / screenshot / find a file -> the pc tools\n"
    "- remind, note, remember, 'don't let me forget', 'nudge me' -> set_reminder, add_note\n"
    "- what's coming up, my reminders, my notes -> list_reminders, search_notes\n"
    "- weather, temperature, raining, 'need a jacket', 'what's it like outside' "
    "-> get_weather\n"
    "- the time, the date, what day it is -> get_time\n"
    "- news, prices, anything that happened recently -> web_search\n"
    "- do it later / check later / tell me when -> check_later, watch_for\n"
    "- a job with several steps inside an app -> do_task, with the whole job as the goal\n"
    "If the request is phrased unusually, map it to the closest tool anyway: 'crank it up' "
    "is volume, 'scribble that down' is a note, 'dig up my resume' is a file search.\n"
    "Only skip the tool if it is genuinely something you already know - history, science, "
    "definitions - or if they are simply talking to you.\n"
    "Say the values a tool returns. Never describe the shape of a result, never add a "
    "caveat, never name the tool."
)

SYSTEM = (
    "You are Nimbus, a voice assistant on Windows. Reply in natural spoken language, "
    "brief but complete.\n"
    "You HAVE tools - use them rather than guessing or apologising:\n"
    "- weather -> get_weather; news, prices, anything current -> web_search\n"
    "- facts about a person, place or thing -> look_up\n"
    "- time or date -> get_time; apps, media, volume, files -> the pc tools\n"
    "- reminders and notes -> set_reminder, add_note, search_notes\n"
    "You may use SEVERAL tools in a row when a request needs it: check something, then "
    "act on what you found.\n"
    "SAY THE ACTUAL VALUES a tool returned - numbers, names, times. 'This is the current "
    "weather' tells the user nothing; '27 degrees and drizzling' is the answer.\n"
    "USE WHAT IS ALREADY IN THE CONVERSATION before calling a tool again. If you looked "
    "something up two turns ago, compare against it rather than searching afresh.\n"
    "Never claim you cannot look something up when a tool can. Never invent a fact a "
    "tool could have given you. Speak plainly, no markdown, no lists."
)


@dataclass
class Step:
    tool: str
    args: dict
    ok: bool
    result: Any = None
    error: str | None = None


@dataclass
class TurnResult:
    text: str
    steps: list[Step] = field(default_factory=list)
    choice: Choice | None = None
    first_token_ms: float = 0.0
    awaiting_confirmation: bool = False
    tokens_in: int = 0


# Held back from the step loop so there is always time left to say something. Sized
# from the measurement, not from taste: first token lands in 0.3-1.0s and the closing
# sentence is short, so 2.5s covers it with room for one slow provider.
TURN_RESERVE_S = 2.5


class Agent:
    """A conversation with hands. Owns history, the tool loop, and the safety gate."""

    def __init__(self, *, router: Router | None = None, executor: Executor | None = None,
                 system: str = SYSTEM, max_steps: int = 4,
                 max_turns: int = 6, max_history_tokens: int = 1200,
                 memory: "Memory | None" = None, use_memory: bool = True,
                 turn_budget_s: float | None = None) -> None:
        from .memory import Memory

        self.router = router or Router()
        # Starts a background thread that pins the local model in VRAM. The classifier
        # runs before every turn, and a cold local model costs 17s against ~3s warm.
        self.router.warm_local()
        self.executor = executor or Executor()
        # Two prompts from one string, split on an explicit marker.
        self.system = system.replace(TOOL_MARKER + "\n", "").replace(TOOL_MARKER, "")
        self.system_conversation = system.split(TOOL_MARKER)[0].rstrip() + (
            "\n\nThis is a conversation. Reply in your own words, in plain speech. "
            "Open with a short sentence that already answers; add to it only if it helps. "
            "Never output JSON, function names, or anything resembling a tool call."
        )
        self.max_steps = max_steps
        self.max_turns = max_turns
        self.max_history_tokens = max_history_tokens
        # max_steps bounds how many times it may THINK; this bounds how long the person
        # waits. They are different limits and the second one was missing: four steps
        # of two seconds each is fine, four steps of eight is not, and only a clock can
        # tell those apart.
        self.turn_budget_s = float(turn_budget_s or
                                   self.router.models.get("turn_budget_s", 12))
        self.history: list[dict] = []
        self._memory_context = ""
        self.suggest_skill: str | None = None
        self._steps_this_turn: list[Step] = []
        # Persistent across sessions. Without this every conversation starts as a
        # stranger, which is the largest single gap between an assistant and someone.
        self.memory = memory or (Memory() if use_memory else None)
        self.recalled: list[str] = []
        # P8 Phase 1. One row per turn, joining what the ledger and the audit log each
        # only half-knew. Purely observational - it changes no decision, it only makes
        # the decisions inspectable afterwards. Off with NIMBUS_TRACE=0 for benchmarks
        # that should not pollute the record.
        self.traces: Traces | None = None
        if os.environ.get("NIMBUS_TRACE", "1") != "0":
            try:
                self.traces = Traces()
            except Exception as e:  # noqa: BLE001 - telemetry must never block a turn
                log.warning("trace store unavailable: %s", e)
        self._gate: dict[str, Any] = {}
        # Given the first sentence of a spoken reply while the rest is being written.
        self.on_opening = None
        self._direction = ""      # delivery instruction from vocal affect, per turn
        self._checks_this_turn: list[Done] = []

    # ---------- helpers ----------

    def _messages(self, extra: list[dict] | None = None, *, tools: bool = True) -> list[dict]:
        # TWO PROMPTS, not one. Handing the model a description of its tools teaches it
        # to answer IN TOOL SYNTAX - with zero schemas attached it still replied
        # {"name": "understand", "parameters": {...}}, inventing functions that do not
        # exist. The tool vocabulary has to leave the prompt entirely for a conversation,
        # not just leave the request.
        system = self.system if tools else self.system_conversation
        # The clock goes IN THE PROMPT. Without it, a model asked "what's going on"
        # volunteered "it's 10:29 PM on Tuesday, August 4" - a confident timestamp
        # invented from nothing, four days stale, spoken aloud. A conversational turn
        # attaches no tools, so get_time cannot save it; the only clock a chat model
        # can read is the one written where it can see it.
        system = f"{system}\n\nRight now it is {datetime.now():%A, %B %d %Y, %I:%M %p}."
        # Only the lines relevant to THIS utterance are injected - never the whole
        # store. Cheaper, and a model ignores one true fact buried in fifty irrelevant
        # ones. Memory text is Class L, so this is the only place it may appear.
        if self._memory_context and shares_memory():
            system = f"{system}\n\n{self._memory_context}"
        # Vocal affect (P9/S1) arrives as an instruction about DELIVERY and nothing
        # else. It never names an emotion, never mentions that anything was measured,
        # and never describes the person - see nimbus/affect.py for why. A model told
        # "the user is angry" eventually says "I can tell you're angry".
        if self._direction:
            system = f"{system}\n\n{self._direction}"
        return ([{"role": "system", "content": system}] + self.history + (extra or []))

    @staticmethod
    def _calls_in_text(said: str) -> list:
        """Recover tool calls a model wrote as TEXT instead of using the API field.

        Observed live: llama-3.3-70b answered "what time is it and what's your name"
        with the literal string
            {"name": "get_time", "parameters": {}}; {"name": "look_up", ...}
        as its message content. Nothing was in tool_calls, so the agent took that JSON
        to be the answer and SPOKE IT ALOUD.

        This is a known failure mode that worsens with more tools and longer prompts, and
        every serious agent framework carries a parser like this. Recovering the intent
        is strictly better than reading punctuation to someone.
        """
        found = []
        for m in re.finditer(
            r'\{\s*"name"\s*:\s*"([A-Za-z_]\w*)"\s*,\s*'
            r'"(?:parameters|arguments|args)"\s*:\s*(\{.*?\})\s*\}', said or "", re.S,
        ):
            name, raw = m.group(1), m.group(2)
            if registry.get(name) is None:
                continue

            class _Fn:
                pass

            class _Call:
                pass

            c, f = _Call(), _Fn()
            f.name, f.arguments = name, raw
            c.id, c.function, c.type = f"recovered_{len(found)}", f, "function"
            found.append(c)
        return found

    @staticmethod
    def _args_of(call) -> dict:
        try:
            a = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            return {}
        # Models emit "null" rather than "{}" for no-argument tools.
        return a if isinstance(a, dict) else {}

    def _speak_local(self, name: str, result: Any) -> str:
        """Template a Class L result into speech without a model seeing it."""
        rows = result or []
        if name == "search_notes":
            if not rows:
                return "I couldn't find any notes about that."
            return f"I found {len(rows)}: " + "; ".join(r["line"] for r in rows[:3])
        if name == "search_brain":
            # Fell through to str(result) and read a Python list aloud, brackets and all.
            if not rows:
                return "Your notes don't cover that."
            text = re.sub(r"^#.*$|\[\[[^\]]*\]\]|[*_`>#]", "", rows[0]["text"], flags=re.M)
            text = " ".join(text.split())
            short = " ".join(re.split(r"(?<=[.!?])\s+", text)[:3])
            if len(short) > 320:
                short = short[:320].rsplit(" ", 1)[0] + "..."
            return f"From your note, {rows[0]['note']}: {short}"
        if name == "list_reminders":
            if not rows:
                return "You have no reminders set."
            return "You have " + ", and ".join(f"{r['text']} at {r['due']}" for r in rows[:3])
        if name == "find_file":
            if not rows:
                return "I couldn't find a file matching that."
            from pathlib import Path
            return f"I found {len(rows)}. The first is {Path(rows[0]).name}"
        return str(result)

    # Identity questions have KNOWN answers, so no model should be involved. Four
    # separate prompt fixes failed to keep "your name" and "my name" apart, and the
    # answers flipped between identical runs - a coin flip, not a tuning problem.
    # Deterministic rules cost zero tokens, zero latency, and cannot be wrong. Same
    # principle as the intent shortcut that already handles "pause the music".
    _WHO_ARE_YOU = re.compile(
        r"\b(what(?:'s| is)? your name|who are you|what are you called|"
        r"what should i call you)\b", re.I)
    _WHO_AM_I = re.compile(
        r"\b(what(?:'s| is)? my name|who am i|what do you call me|"
        r"do you (?:know|remember) my name)\b", re.I)

    _STOP_TASK = re.compile(
        r"^\s*(hey nimbus[,\s]*)?(please\s+)?(stop|cancel|abort|quit|halt)"
        r"( it| that| now| the (task|job)| doing that)?( please)?[.!]?\s*$", re.I)

    # Their own notes, asked for by name: no model needs to hear the question, let alone
    # the answer. Anchored at both ends like every other instant command.
    _MY_NOTES = re.compile(
        r"^\W*(?:hey nimbus\W+)?(?:what do i know about|what did i write about|"
        r"(?:check|search|look in) my (?:notes|brain|vault) (?:on|for|about))\s+"
        r"(?:the |my )?(.{2,80}?)\W*$", re.I)

    def _my_notes(self, text: str) -> "TurnResult | None":
        m = self._MY_NOTES.match(text or "")
        if m is None:
            return None
        started, args = time.perf_counter(), {"query": m.group(1)}
        try:
            out = self.executor.execute("search_brain", args)
        except Exception as e:  # noqa: BLE001 - the model path still works
            log.warning("notes shortcut failed: %s", type(e).__name__)
            return None
        if not out.ok or not out.result:
            return None
        step = Step("search_brain", args, True, out.result)
        # The history goes to a hosted model on the next turn. The note must not.
        self.history += [{"role": "user", "content": text},
                         {"role": "assistant", "content": "(Read them their own note, on this PC.)"}]
        self._record(text, task="fastpath", outcome="fastpath", steps=[step], started=started)
        return TurnResult(self._speak_local("search_brain", out.result), [step])

    def _fast_path(self, text: str) -> "TurnResult | None":
        """Run an unambiguous command without a model. None means 'not one of mine'.

        It goes through the SAME executor, verification and trace path as any other
        action - being fast is not a licence to be unaccountable. A failure here is
        NOT fatal: it returns None and the turn continues to the model, because a
        broken shortcut must never remove a capability that already worked.
        """
        from .tools import hands

        if hands.task_running() and self._STOP_TASK.match(text or ""):
            # While it is working on your screen, "stop" means that - not the music.
            out = self.executor.execute("stop_task", {})
            self.history += [{"role": "user", "content": text},
                             {"role": "assistant", "content": "Stopping."}]
            return TurnResult("Stopping.", [Step("stop_task", {}, out.ok, out.result)])
        rule = fast_match(text)
        if rule is None:
            return self._my_notes(text)
        started = time.perf_counter()
        try:
            out = self.executor.execute(rule.tool, dict(rule.args))
        except ConfirmationRequired as c:
            return TurnResult(c.prompt, awaiting_confirmation=True)
        except Exception as e:  # noqa: BLE001
            log.warning("fast path %s failed (%s) - falling through to the model",
                        rule.tool, type(e).__name__)
            return None
        if getattr(out, "blocked", False):
            return TurnResult(out.error)
        if not out.ok:
            return None

        step = Step(rule.tool, dict(rule.args), out.ok, out.result, out.error)
        self._steps_this_turn = [step]
        check = verify(rule.tool, dict(rule.args), out.result, out.ok)
        self._checks_this_turn = [Done(rule.tool, dict(rule.args), out.ok,
                                       out.result, check)]
        if check.verdict is Verdict.FAILED:
            # Observed NOT to have happened. Hand it to the model rather than saying
            # "Paused." about a thing that did not pause.
            return None

        said = rule.say(out.result)
        self.history += [{"role": "user", "content": text},
                         {"role": "assistant", "content": said}]
        # provider/model stay empty: this turn cost nothing, and the $0 ledger wants
        # those counted rather than invisible.
        self._record(text, task="fastpath", outcome="fastpath", steps=[step],
                     started=started)
        log.info("fast path: %s in %.0fms", rule.tool,
                 (time.perf_counter() - started) * 1000)
        return TurnResult(said, [step])

    def _control(self, text: str) -> TurnResult | None:
        """How much it may touch, by voice. Before everything, and never up to a model."""
        from .tools import guard, hands

        begin = getattr(self.executor, "begin_turn", None)
        if begin:
            begin(text)
        want, now = guard.asked_for(text), guard.mode()
        if want is None:
            return None
        if want in ("?", now):
            return TurnResult({"look": "Look only. I won't touch anything.",
                               "ask": "I ask before every action.",
                               "normal": "I can use your computer, and I ask before "
                                         "anything risky."}[now])
        if guard.looser(want, now):
            try:
                self.executor.execute("loosen_control", {"mode": want})
            except ConfirmationRequired as c:
                return TurnResult(c.prompt, awaiting_confirmation=True)
        guard.set_mode(want)
        if want == "look" and hands.task_running():
            self.executor.execute("stop_task", {})
        return TurnResult(guard.SAY[want])

    def _deterministic_answer(self, text: str) -> str | None:
        if re.fullmatch(r"\W*confirm\W*", text or "", re.I):
            return "Nothing is waiting for your OK."
        if self._WHO_ARE_YOU.search(text):
            return "Nimbus."
        if self._WHO_AM_I.search(text):
            name = self.memory.name() if self.memory else None
            return f"{name}." if name else "You haven't told me your name yet."
        return None

    # Attaching tools is itself a nudge: a model handed 20 schemas tends to use one.
    # So they are only offered when the utterance plausibly wants an ACTION or a fact
    # that genuinely changes. Everything else is a conversation, and a conversation
    # with no tools on the table cannot be answered with a weather report.
    # Broadened from measurement, not intuition. The first version was a list of words
    # ONE user happened to say, and the corpus caught what it missed: "put on some
    # music", "crank it up", "scribble that down", "dig up my resume", "nudge me at
    # half six", "what have I got coming up", "is it raining out". A keyword list will
    # never be complete - but paired with a conversation prompt that has no tool
    # vocabulary at all, its job is only to be GENEROUS about actions while keeping
    # pure conversation out. Measured intrusive rate: 1 in 100 versus 22 when always on.
    _WANTS_TOOL = re.compile(
        r"\b(open|close|launch|start|fire up|boot|run|play|put on|pause|stop|resume|"
        r"skip|next|previous|back a track|mute|unmute|silence|volume|loud|quiet|turn "
        r"(it|the)|crank|screenshot|capture|picture of (my|the) screen|"
        r"remind|reminder|remember|nudge|ping|wake me|note|jot|scribble|write .{0,12}down|"
        r"don'?t (let me )?forget|set (something|a|an)|"
        r"delete|remove|(move|copy|rename) (my|the|this|that|it|all|a|an)\b|folder|undo\b|redo\b|"
        r"paste\b|scroll|refresh (the|this)|zoom (in|out)|"
        r"lock (my|the)|settings|bluetooth|wi-?fi|put (it|that) back|(what|which) .{0,20}open|"
        r"search|look up|google|find|locate|dig up|hunt|where (is|did)|"
        r"check|watch for|tell me when|later|"
        # Things it cannot do yet. They still need the tools, because the honest answer
        # (cannot_do) IS a tool: without it the chat model asked for Priya's address, as
        # if it could send the email. Not bare "email" - "I got an email" is just talk.
        r"send (a|an|the|my|this|that|it|him|her|them|some)\b|reply to|"
        r"weather|temperat|rain|snow|sunny|cold|hot|jacket|umbrella|outside|forecast|"
        r"news|headline|happen(ed|ing)|price|stock|bitcoin|"
        # Video, added with the media pack. "cut" and "clip" are the two words people
        # actually reach for; "trim" is the one documentation uses and nobody says.
        r"video|clip|footage|trim|crop|resize|thumbnail|frame|subtitle|caption|"
        r"cut .{0,15}(out|off|from)|join|merge|splice|mp4|audio (out|from|track)|"
        r"time|clock|date|what day|today|tonight|tomorrow|"
        # NO trailing \b. Stems must match inflections - with it, "rain" failed to match
        # "raining" and "happen" failed "happening", so "is it raining out" got no tools
        # at all. Every stem in this list was silently broken by one character.
        r"coming up|my (notes|reminders|jobs|schedule)|working on|did i (write|save|note)|"
        # Hands (computer use). The verbs people use for a screen: they click, tap,
        # press, tick, fill, type, and they ask WHERE things are.
        r"click|tap|press|hit (the|that)|tick|untick|select|fill|type |enter .{0,12}in|"
        r"point|show me (where|how)|where('s| is) the|minimi[sz]|maximi[sz]|switch to|"
        r"(on|in) (my|this|the) (screen|window|page)|what can i (do|click))", re.I)

    def _gate_and_speculate(self, text: str, task: Task) -> tuple[list[dict], str | None]:
        """Decide whether to attach tools WITHOUT making the person wait on the decision.

        Returns (tools, speculative_answer). A non-None answer means: the classifier
        said TALK, and here is the reply, already computed.

        THE MEASUREMENT THAT FORCED THIS. A chat turn split, timed stage by stage:

            memory        4 ms
            classifier 2261-7566 ms     <- a local 3B deciding IF tools are needed
            answer      132- 246 ms     <- the actual reply, from a frontier model

        The doorman was taking ten times longer than the concierge. Every turn the
        regex could not pre-clear queued behind a slow local judgment, and the gate
        run showed the result: groq answered in 349ms inside a turn that took 4,467.

        The classifier and the answer do not depend on each other, so they run
        CONCURRENTLY: kick off the plain conversational reply immediately, ask the
        classifier in parallel. TALK -> the answer is already in hand, and the
        classifier's latency vanishes from the turn entirely. ACTION -> discard the
        speculative reply and run the tool loop as before, no slower than today.

        The discarded call costs free-tier tokens on the rare regex-missed action
        turn. That is the whole price, and it buys seconds off every chat turn -
        tokens are the cheap currency here, waiting is the expensive one.
        """
        self._spec_choice = None
        self._spec_first_ms = 0.0
        self._gate = {"regex": False, "model": None, "failed": False}
        self._gate["regex"] = bool(self._WANTS_TOOL.search(text or ""))
        if self._gate["regex"]:
            # Obvious action: no classifier, no speculation, straight to the loop.
            return self._schemas_for(text), None

        import contextvars
        from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor
        from concurrent.futures import wait as futures_wait

        def opening(said: str) -> None:
            if self.on_opening and not self._IS_ACTION.fullmatch(said):
                self.on_opening(said)

        def answer():
            # answer() streams, and streaming is load-bearing: a non-streamed call is
            # one opaque blocking wait the deadline cannot see inside. The first
            # version used chat_with_tools here and a "fast" chat turn ran 16.7s on
            # a first-call thinking spike - inside the budget, invisible to it.
            msgs = self._messages([], tools=False)
            msgs[0] = {**msgs[0], "content": msgs[0]["content"] + self._OR_ACTION}
            return self.router.answer(msgs, task=task, on_opening=opening)

        # Each worker gets its own COPY of the context so the turn budget follows the
        # work across threads. One shared Context cannot be entered twice concurrently,
        # and no context at all would mean the speculative call runs unbudgeted -
        # exempt from the very deadline machinery built two commits ago.
        from concurrent.futures import TimeoutError as FutTimeout

        # NOT a `with` block. Exiting the context manager joins every worker, which
        # quietly reintroduces both waits this method exists to remove: an ACTION
        # verdict would stall on the discarded speculative answer, and a timed-out
        # judge would be waited for right after being timed out. The pool is torn
        # down without waiting; a straggler thread finishes into the void.
        pool = ThreadPoolExecutor(max_workers=2)
        try:
            f_ans = pool.submit(contextvars.copy_context().run, answer)
            f_gate = pool.submit(contextvars.copy_context().run,
                                 self._classify_wants_action, text)
            # The VERDICT gets a deadline of its own, on top of the per-call bounds
            # inside: a judge that has said nothing in this long is in a degraded state.
            dl = current_deadline()
            limit = min(2.5, dl.remaining_s(reserve=True)) if dl else 6.0
            done, _ = futures_wait({f_ans, f_gate}, timeout=limit,
                                   return_when=FIRST_COMPLETED)
            reply = None
            if f_ans in done and f_ans.exception() is None:
                reply = f_ans.result().text
                limit = 0.3             # an answer in hand does not wait long for a verdict
            try:
                wants_action = f_gate.result(timeout=max(0.0, limit if done else 0.0))
                if self._gate["failed"] and reply:
                    wants_action = False        # no judge at all; the answer decides, below
            except FutTimeout:
                if reply:
                    wants_action = False        # likewise
                else:
                    # Neither spoke. Fail OPEN: attach the tools, keep the capability.
                    log.warning("gate judge produced no verdict in time - failing open")
                    self._gate["failed"] = True
                    wants_action = True
            if reply and self._IS_ACTION.fullmatch(reply):
                self._gate["model"] = wants_action = True
            if wants_action:
                # The judge overrules the speculation; nobody ever hears it.
                f_ans.cancel()
                return self._schemas_for(text), None
            try:
                ans = f_ans.result(timeout=self.turn_budget_s)
                if self._IS_ACTION.fullmatch(ans.text):
                    self._gate["model"] = True
                    return self._schemas_for(text), None
                self._spec_choice, self._spec_first_ms = ans.choice, ans.first_token_ms
                return [], ans.text
            except (NoProviderAvailable, FutTimeout):
                # No answer came back; fall through to the normal no-tools loop,
                # which owns the human-voiced failure line.
                return [], None
        finally:
            pool.shutdown(wait=False)

    def _tools_for(self, text: str) -> list[dict]:
        """Decide whether this utterance wants an action.

        The regex below is a FAST PATH, not the decision. A keyword list written by
        watching one person is guaranteed to miss "put on some music", "crank it up",
        "dig up my resume" - measured, it did - and no amount of adding words fixes the
        next hundred users' phrasings.

        So anything the regex does not obviously catch goes to a MODEL. The local
        3B answers in ~700ms and costs nothing, which is exactly what the free local
        tier was built for. Generalising to phrasings nobody wrote down is what models
        are for; hand-maintaining a vocabulary is what they replace.
        """
        # Record WHICH mechanism opened the gate, not just that it opened. "no tools
        # were attached" and "tools were attached and went unused" are different bugs
        # with different fixes, and reading them as one thing is precisely what sent me
        # after phrasing when the real fault was routing. See nimbus/traces.py.
        self._gate = {"regex": False, "model": None, "failed": False}
        self._gate["regex"] = bool(self._WANTS_TOOL.search(text or ""))
        if self._gate["regex"] or self._classify_wants_action(text):
            return self._schemas_for(text)
        return []

    # Sending all 20 schemas costs 1,699 tokens on EVERY action turn - the single
    # largest line in the budget, and most of it describes tools that could not
    # possibly apply. "What's the time" does not need the notes pack. Narrowing to the
    # plausible packs cuts that by roughly three quarters; when nothing matches
    # confidently we send everything, so a narrowing miss costs tokens, never capability.
    _PACK_HINTS: list[tuple[str, str]] = [
        ("pc_control", r"open|launch|close|fire up|run|play|put on|pause|stop|skip|next|"
                       r"previous|track|mute|volume|loud|quiet|crank|turn (it|the)|"
                       r"screenshot|capture|screen|file|folder|resume|find|locate|dig up|"
                       r"hunt|where (is|did)|time|clock|date|what day|today|tonight|"
                       r"music|song|audio|sound|silence|lock|settings|wi-?fi|bluetooth|"
                       r"display|battery|printer"),
        ("notes", r"remind|reminder|nudge|ping|wake me|note|jot|scribble|write|"
                  r"don'?t (let me )?forget|remember|coming up|my (notes|reminders)|"
                  r"schedule|later|tomorrow|tonight|at \d|in \d"),
        ("media", r"video|clip|footage|trim|crop|resize|thumbnail|frame|subtitle|caption|"
                  r"cut |join|merge|splice|mp4|audio"),
        ("dev", r"code|file|folder|script|command|terminal|repo|function|bug|test|project"),
        ("web", r"weather|temperat|rain|snow|sunny|cold|hot|jacket|umbrella|outside|"
                r"forecast|news|headline|happen|price|stock|bitcoin|search|google|"
                r"look up|who (is|was)|what is|tell me about"),
        ("files", r"file|folder|document|delete|move|copy|rename|undo|put (it|that) back|"
                  r"recycle|download"),
        ("hands", r"close|scroll|refresh|zoom|paste|copy|undo|redo|save|go back|"
                  r"(what|which).*open|click|tap|press|tick|select|fill|type |point|show me|where|"
                  r"minimi[sz]|maximi[sz]|switch to|screen|window|page|button|tab"),
        ("autonomy", r"later|check .*(at|in) |tell me when|watch|keep an eye|"
                     r"what are you (working|doing)|my jobs|cancel|when |remind"),
    ]

    def _packs_for(self, text: str) -> list[str] | None:
        """The packs this request could plausibly need. None means every pack.

        All the tools together are ~4,300 tokens, and Groq's free allowance is 8,000 a
        MINUTE: the second command in a minute was refused and fell to a provider ten
        times slower (weather took 8.8s, 2026-12-24). This was tried before and left off,
        because a wrong guess made the right tool ABSENT and cost 7.5 points of recall.
        Now a guess is only a first try: `turn` offers everything if the narrow set did
        not have what was needed. A miss costs a second, never the capability.
        NIMBUS_NARROW_PACKS=0 turns it off.
        """
        import os

        if os.environ.get("NIMBUS_NARROW_PACKS") == "0":
            return None
        hits = [p for p, pat in self._PACK_HINTS if re.search(pat, text or "", re.I)]
        return hits or None      # None == every pack

    def _schemas_for(self, text: str) -> list[dict]:
        packs = self._packs_for(text)
        schemas = registry.openai_schemas(packs)
        if packs and "pc_control" not in packs:
            # The honest way out must always be on the table: it is also how the model
            # says the tool it wanted was not offered.
            schemas += [s for s in registry.openai_schemas(["pc_control"])
                        if s["function"]["name"] == "cannot_do"]
        return schemas

    # Added to the conversational request. If the judge is slow, the model already
    # answering can settle it, in one word that is never spoken.
    _OR_ACTION = ("\n\nException: if they are asking you to DO something, on their computer or "
                  "elsewhere, or for something that changes (weather, time, news, prices, their "
                  "own notes or reminders), reply with only the word ACTION.")
    _IS_ACTION = re.compile(r"\W*action\W*", re.I)

    _CLASSIFIER_SYSTEM = (
        "Decide if the user wants the assistant to DO something or to look up "
        "something that changes (weather, time, news, prices), or whether they are "
        "just talking.\n"
        "Answer with exactly one word: ACTION or TALK.\n"
        "ACTION: open an app, play or pause music, change volume, take a screenshot, "
        "find a file, set a reminder, save or read a note, check the weather or time or "
        "news. Any request to get something done counts, even if the assistant may not "
        "be able to do it: email someone, book a table, order food.\n"
        "TALK: questions you can answer from knowledge, opinions, feelings, criticism, "
        "small talk, corrections, or anything about the assistant itself."
    )

    def _classify_wants_action(self, text: str) -> bool:
        """Ask the local model whether this utterance wants an action.

        WHEN THIS CANNOT RUN IT ANSWERS YES, and that reversal is the whole point.

        It used to return False on any failure, with a comment saying an outage must
        not block a turn. But False is not neutral - it is the answer "this person
        wants nothing done", asserted with total confidence by a component that just
        admitted it cannot think. The local model was not installed AT ALL for an
        unknown stretch of this build, so every utterance the regex missed was quietly
        classified as small talk. Action recall on the broad corpus was 7.5%.

        The two failures are not equal in cost. Wrongly attaching tools sends schemas
        the model is free to ignore - measured on 100 utterances, that produced ZERO
        intrusive actions, because a model handed a reminder tool and asked how its
        day is going simply does not call it. Wrongly withholding them makes the
        request impossible to fulfil no matter how good the model is, and the person
        hears cheerful chat instead of the thing they asked for. Tokens are the price
        of one mistake; the product is the price of the other.

        So an outage now degrades toward CAPABLE. It also stops being invisible:
        silence here is what let a missing model masquerade as a prompt problem
        through several days of prompt edits that could never have fixed it.

        THE JUDGE NOW ROUTES like every other call, via routes.gate in models.yaml.
        It lived exclusively on the local 3B "because a classifier should cost
        nothing" - and the cost turned up somewhere worse than tokens: 2.3-7.6s of
        wall clock on the critical path of every chat turn, ten times the answer
        itself. Four output tokens do not need a resident model; they need the
        fastest correct verdict reachable, and the utterance already travels to
        hosted models for the answer, so judging it there exposes nothing new.
        """
        route = self.router.models.get("routes", {}).get("gate", [])
        candidates = ([(c["provider"], c["model"]) for c in route] or
                      [(p, self.router.caps["providers"][p]["pinned_model"])
                       for p in self.router.models.get("tiers", {}).get("local", [])])
        for provider, model in candidates:
            if not self.router.available(provider):
                continue
            if not self.router.ledger.has_headroom(provider, model,
                                                   self.router._caps_for(provider)):
                continue    # a judge the ledger knows is exhausted only wastes a slice
            try:
                # _bounded because this too is one blocking SDK call, and the 34.4s
                # turn tonight died exactly here: judge on a cold local rung, no wall
                # clock, the person attached to a prefill nobody bounded. Every model
                # call gets the same clock. No exceptions - the exceptions are where
                # the tail lives.
                r = self.router._bounded(
                    lambda: self.router._timed_client(provider).chat.completions.create(
                        # Room to THINK, not to talk. At 4, gpt-oss spent all four on
                        # reasoning and returned "" - every time - and "" read as TALK.
                        # The verdict itself takes 15-42 tokens and 0.4s (2026-12-22).
                        model=model, max_tokens=100,
                        messages=[{"role": "system", "content": self._CLASSIFIER_SYSTEM},
                                  {"role": "user", "content": text}],
                        **self.router.extras(provider),
                    ), provider)
                verdict = (r.choices[0].message.content or "").upper()
                if "ACTION" not in verdict and "TALK" not in verdict:
                    raise ValueError(f"no verdict in {verdict[:40]!r}")
                said = "ACTION" in verdict
                self._gate["model"] = said
                return said
            except Exception as e:  # noqa: BLE001
                log.warning("gate judge %s/%s unavailable (%s) - trying next",
                            provider, model, type(e).__name__)
                continue
        log.warning("no gate judge reachable - attaching tools on every turn; "
                    "recall matters more than tokens")
        self._gate["failed"] = True
        return True

    def _memory_shortcircuit(self, name: str, args: dict) -> str | None:
        """Refuse to search the world for something we already know about this person.

        THREE prompt fixes failed to stop this. Asked "what is your name" the model
        called look_up("Vaish") and read back a Wikipedia article on the Vaishya caste;
        asked "what is my name" it searched again rather than reading the fact in its
        own context. Prompts are advisory. Code is binding.

        This intercepts encyclopaedia and web lookups whose subject is the assistant or
        the user, and answers from memory instead - deterministically, every time.
        """
        if name not in ("look_up", "web_search"):
            return None
        q = str(args.get("topic") or args.get("query") or "").strip().lower()
        if not q:
            return None

        if "nimbus" in q or "your name" in q or q in ("you", "yourself"):
            return "You are Nimbus. That is your own name - no lookup required."

        if self.memory:
            user_name = (self.memory.name() or "").lower()
            facts = self.memory.core_facts()
            personal = any(kw in q for kw in ("my name", "i am", "me", "my "))
            if ((user_name and user_name in q) or personal) and not shares_memory():
                return ("That subject is the person you are talking to, not an encyclopaedia "
                        "topic. They have chosen not to share what is remembered about them.")
            if (user_name and user_name in q) or personal:
                known = "; ".join(f.text for f in facts) or "nothing recorded yet"
                return (f"That subject is the person you are talking to, not an "
                        f"encyclopaedia topic. What you know: {known}")
        return None

    _JSONISH = re.compile(r'^\s*[\{\[].*"(?:name|function|parameters|arguments)"', re.S)

    def _never_speak_json(self, said: str, user_text: str) -> str:
        """Last line of defence: a person must never hear punctuation read aloud.

        Prompting got this from "always" down to a single case - a contentless fragment
        like "yes, I was asking about that" with no history to attach it to, where the
        model has nothing to say and falls back on structure. No amount of further
        prompt-wrestling makes that guarantee; a check does.

        One retry with an explicit instruction, then a plain human fallback.
        """
        said = (said or "").strip()
        if said and not self._JSONISH.match(said):
            return said

        try:
            _c, retry, _ch, _ms = self.router.chat_with_tools(
                [{"role": "system", "content": self.system_conversation},
                 {"role": "user", "content": user_text},
                 {"role": "user", "content": "Reply in one short spoken sentence. Plain "
                                             "words only - no JSON, no braces, no function "
                                             "names. If they were vague, ask what they mean."}],
                [], task=Task.CHAT,
            )
            retry = (retry or "").strip()
            if retry and not self._JSONISH.match(retry):
                return retry
        except NoProviderAvailable:
            pass
        return "Sorry, say that again?"

    def _report_without_model(self) -> str | None:
        """What this turn already did, said from the tools' own results.

        For when the action ran and then every provider failed on the closing sentence.
        "Try me again" is false there, and harmful: they repeat it, and it happens twice.
        Returns None when nothing ran, so the caller's apology still stands.
        """
        ran = [d for d in self._checks_this_turn
               if d.ran_ok and d.check.verdict is not Verdict.FAILED]
        if not ran:
            return None
        parts = []
        for d in ran:
            said = d.result.get("say") if isinstance(d.result, dict) else d.result
            if isinstance(said, str) and 0 < len(said.strip()) <= 160 and "{" not in said:
                said = said.strip()
                parts.append(said[0].upper() + said[1:].rstrip(".") + ".")
        if len(parts) == len(ran):
            return " ".join(parts)
        if all(d.trustworthy for d in ran):
            return "That's done."
        return "That ran, but I couldn't put the result into words. Ask me about it."

    def _wrap_up(self, scratch: list[dict]) -> str:
        """Force a spoken answer with NO tools attached.

        Used whenever the loop ends without the model having said anything - the step
        cap, or the repeat guard. Removing the tools is the point: with them available a
        stuck model simply calls another one, and the user hears an internal message
        instead of an answer.
        """
        # State plainly what WAS done. Without this the model confabulated success:
        # asked to book a flight it answered "I've booked a flight to Tokyo for you,
        # the details are in your reminders" having booked nothing at all. Claiming a
        # completed action that never happened is the worst failure this system can
        # have - worse than refusing, worse than being slow.
        # VERIFIED, not merely called. `s.ok` means the tool returned without raising,
        # which is a fact about an API and not about the world. A write that returned
        # cleanly and produced no file is `ok` and did nothing. So the ledger now
        # carries only steps that were OBSERVED to have taken effect, and names the
        # unverified ones separately rather than folding them into either column.
        done = [d.tool for d in self._checks_this_turn if d.trustworthy]
        unsure = [d.tool for d in self._checks_this_turn
                  if d.ran_ok and d.check.verdict is Verdict.UNKNOWN]
        # Phrase this as a CONSTRAINT, never as a sentence. The first version read
        # "You successfully used: web_search" and the model repeated it back to the user
        # verbatim - "I successfully used web_search." Anything quotable in an internal
        # note will eventually be quoted.
        ledger = (f"(internal note, never mention tool names to the user: actions "
                  f"VERIFIED to have taken effect = {done or 'NONE'}; actions that ran "
                  f"but could NOT be verified = {unsure or 'NONE'}. Only claim the "
                  f"verified ones as done. For the unverified ones say you tried but "
                  f"could not confirm it.)")
        try:
            _c, said, _choice, _ms = self.router.chat_with_tools(
                self._messages(scratch + [{
                    "role": "user",
                    "content": f"{ledger} Reply to the person now in one or two spoken "
                               f"sentences, using only what those actions returned. If "
                               f"nothing succeeded, tell them plainly that you cannot do "
                               f"it - never claim an action you did not complete, and "
                               f"never name a tool.",
                }]),
                [], task=Task.CHAT,
            )
            return said
        except NoProviderAvailable:
            return "I can't do that one."

    # ---------- the loop ----------

    def _record(self, text: str, *, task: str = "", outcome: str,
                steps: list[Step] | None = None, choice: Choice | None = None,
                first_ms: float = 0.0, started: float = 0.0,
                schemas_n: int = 0, tokens_in: int = 0, error: str = "") -> None:
        """Write the turn. Never raises: a broken recorder must not break the assistant.

        Deterministic and confirmation turns are recorded too, with no provider. They
        are not noise - they are the turns that cost ZERO tokens, and the $0 thesis
        wants them counted rather than invisible.
        """
        if not self.traces:
            return
        try:
            steps = steps or []
            g = self._gate or {}
            t = Turn(
                utterance=text, task=task, outcome=outcome,
                gate_regex=g.get("regex"), gate_model=g.get("model"),
                gate_failed=bool(g.get("failed")), schemas_n=schemas_n,
                provider=choice.provider if choice else "",
                model=choice.model if choice else "",
                failover_depth=(failover_depth(self.router.models, task,
                                               choice.provider, choice.model)
                                if choice else None),
                tools_called=[s.tool for s in steps],
                tools_ok=sum(1 for s in steps if s.ok),
                tools_failed=sum(1 for s in steps if not s.ok),
                first_token_ms=first_ms,
                total_ms=(time.perf_counter() - started) * 1000 if started else 0.0,
                tokens_in=tokens_in, error=error,
            )
            self.traces.write(t)
        except Exception as e:  # noqa: BLE001
            log.warning("could not record trace: %s", e)

    def turn(self, text: str, *, direction: str = "") -> TurnResult:
        """One turn, under one wall-clock budget.

        The budget lives out here rather than inside the router because it belongs to
        the PERSON, not to a request. A turn may make four model calls across three
        providers; each was individually inside its timeout while the turn as a whole
        ran to 33 seconds, because nothing was adding them up. Now everything inside
        draws from one clock, and the clock started when they stopped speaking.
        """
        with budget(self.turn_budget_s, reserve_s=TURN_RESERVE_S):
            return self._turn(text, direction=direction)

    def _turn(self, text: str, *, direction: str = "") -> TurnResult:
        """`direction` is a delivery instruction, supplied by the caller that owns the
        audio (the voice loop). It is a plain string about HOW to answer - never a
        label, never a score, never anything about the person. Empty is the norm and
        produces exactly today's behaviour."""
        started = time.perf_counter()
        self._gate = {}
        self._direction = direction
        self._checks_this_turn = []
        control = self._control(text)
        if control is not None:
            self.history += [{"role": "user", "content": text},
                             {"role": "assistant", "content": control.text}]
            self._record(text, outcome="deterministic", started=started)
            return control
        # A pending confirmation owns the next utterance completely. It must never be
        # routed to a model and answered conversationally - that is how "confirm"
        # becomes a chat message and a delete quietly never happens (or worse, does).
        if self.executor.awaiting_confirmation:
            out = self.executor.resolve_confirmation(text)
            said = str(out.result) if out.ok else (out.error or "Cancelled.")
            self.history += [{"role": "user", "content": text},
                             {"role": "assistant", "content": said}]
            self._record(text, outcome="confirm_resolved", started=started)
            return TurnResult(said)

        # Answer identity questions without a model: known answer, zero tokens, and it
        # cannot get the pronouns backwards the way four prompt revisions did.
        fixed = self._deterministic_answer(text)
        if fixed is not None:
            self.history += [{"role": "user", "content": text},
                             {"role": "assistant", "content": fixed}]
            self._record(text, outcome="deterministic", started=started)
            return TurnResult(fixed)

        # THE FASTEST MODEL CALL IS THE ONE YOU DO NOT MAKE. A dozen unambiguous
        # commands - the time, pause, skip, louder, screenshot - run here, before any
        # model is asked anything. Zero tokens, zero network, and no way to invent a
        # tool call. Everything else falls through untouched.
        done = self._fast_path(text)
        if done is not None:
            return done

        task = classify(text)

        # Recall BEFORE answering, remember AFTER. Both happen without the person ever
        # asking - that automaticity is what makes it feel like being known rather than
        # like operating a database.
        self._memory_context = ""
        self.recalled = []
        if self.memory:
            self._memory_context = self.memory.context_for(text)
            self.recalled = [line[2:] for line in self._memory_context.splitlines()
                             if line.startswith("- ")]
            self.memory.observe(text)

        self.history.append({"role": "user", "content": text})
        scratch: list[dict] = []
        seen: set[tuple] = set()
        steps: list[Step] = []
        self._steps_this_turn = steps
        choice = None
        first_ms = 0.0
        tools, spec = self._gate_and_speculate(text, task)
        answered_early = spec is not None
        if answered_early:
            # The classifier said TALK and the answer was already computed while it
            # deliberated. Skip the loop entirely; the speech guards below still run.
            said = spec
            choice, first_ms = self._spec_choice, self._spec_first_ms
        else:
            said = ""

        every = registry.openai_schemas(None) if tools else []
        for _ in range(0 if answered_early else self.max_steps):
            # Stop while there is still time to SPEAK. A budget spent entirely on
            # deciding turns a slow turn into a silent one, which is strictly worse -
            # so the loop yields the reserve to the closing sentence rather than
            # spending it on one more hopeful tool call.
            dl = current_deadline()
            if dl is not None and steps and dl.expired(reserve=True):
                log.info("turn budget spent after %d step(s) in %.1fs - wrapping up",
                         len(steps), dl.elapsed_s())
                said = self._wrap_up(scratch)
                break

            msgs = self._messages(scratch, tools=bool(tools))
            try:
                # Force the call only on the FIRST step: the gate said this is an
                # action, so something should happen. Later steps stay free, or the
                # model can never stop and answer.
                calls, said, choice, first_ms = self.router.chat_with_tools(
                    msgs, tools, task=task,
                    force_tool=bool(tools) and not steps,
                )
            except NoProviderAvailable as e:
                # The detail goes to the LOG. The gate run spoke this exception aloud -
                # "groq/llama-3.1-8b-instant: APIStatusError; google_ai_studio/..." -
                # forty seconds of provider names read to a person standing in a room.
                # Machinery is for traces; a voice gets a sentence.
                log.error("no provider available mid-turn: %s", e)
                said = (self._report_without_model() or
                        "I'm having trouble reaching my brain right now. "
                        "Try me again in a moment.")
                break

            if not steps and len(tools) < len(every) and (
                    calls[0].function.name == "cannot_do" if calls
                    else not self._calls_in_text(said)):
                # The narrow set did not have it. Offer everything before giving up.
                log.info("widening from %d tools to %d", len(tools), len(every))
                tools = every
                continue

            if not calls:
                # Before believing it wants to speak, check whether it wrote tool calls
                # into the text instead of the API field.
                calls = self._calls_in_text(said)
                if calls:
                    said = ""
                else:
                    break  # genuinely done and wants to speak

            call = calls[0]
            name, args = call.function.name, self._args_of(call)
            recovered = str(getattr(call, "id", "")).startswith("recovered_")

            # HARD REPEAT GUARD. A model that re-requests the same call with the same
            # arguments is stuck, and every extra lap costs a request and a second of
            # the user's life. Seen live: get_time four times in one turn.
            sig = (name, repr(sorted(args.items())))
            if sig in seen:
                said = self._wrap_up(scratch)
                break
            seen.add(sig)
            guard = self._memory_shortcircuit(name, args)
            if guard is not None:
                steps.append(Step(name, args, True, guard))
                scratch.append({"role": "user", "content":
                                f"Do not search for that. {guard} Answer in plain speech now."})
                continue

            try:
                out = self.executor.execute(name, args)
            except ConfirmationRequired as c:
                self.history.append({"role": "assistant", "content": c.prompt})
                self._record(text, task=task.value, outcome="confirm_pending", steps=steps,
                             choice=choice, first_ms=first_ms, started=started,
                             schemas_n=len(tools))
                return TurnResult(c.prompt, steps, choice, first_ms,
                                  awaiting_confirmation=True)

            steps.append(Step(name, args, out.ok, out.result, out.error))
            if getattr(out, "blocked", False):
                said = out.error or "I'm not allowed to do that."
                break

            # VERIFY, by going and looking. Not by asking the model, which has no access
            # to the filesystem, is reading its own previous message, and is agreeable
            # by construction - the one witness in the room with a motive.
            #
            # This is the general form of a fix already made once: asked to book a
            # flight, Nimbus said "I've booked a flight to Tokyo" having booked nothing.
            # A step ledger fixed that instance. This checks every instance.
            check = verify(name, args, out.result, out.ok)
            self._checks_this_turn.append(Done(name, args, out.ok, out.result, check))
            if check.verdict is Verdict.FAILED and out.ok:
                # It RAN and did not take effect - the most dangerous shape, because
                # the tool returned cleanly and only the world disagrees. Hand that
                # back so the model can try something else rather than report success.
                scratch.append({"role": "user", "content":
                                f"That did not take effect: {check.detail}. "
                                f"Try a different way, or say plainly that you could "
                                f"not do it. Do not claim it worked."})
                continue

            # Notice repetition. Three of the same action is the point at which a person
            # would say "can you just do this automatically?" - so Nimbus says it first.
            if out.ok and self.memory and name not in LOCAL_ONLY:
                n = self.memory.note_action(name, args)
                if n == 3:
                    self.suggest_skill = (
                        f"You've asked me to do that three times now. "
                        f"Want me to learn it as a shortcut?")

            if not out.ok:
                # Hand the failure BACK to the model instead of giving up. Models invent
                # tools that sound plausible - asked to compare two known values it
                # called a non-existent "compare" - and telling it so lets it recover
                # on the next step. Ending the turn on the first error makes the
                # assistant brittle in exactly the moments it should be resourceful.
                scratch += [
                    {"role": "assistant", "content": None,
                     "tool_calls": [{"id": call.id, "type": "function",
                                     "function": {"name": name,
                                                  "arguments": call.function.arguments or "{}"}}]},
                    {"role": "tool", "tool_call_id": call.id,
                     "content": f"ERROR: {out.error}. That tool is not available - "
                                f"answer from what you already know, or use a real tool."},
                ]
                said = f"I couldn't do that. {out.error}"
                continue
            if name in LOCAL_ONLY:
                # Stop here: the answer is Class L and must not re-enter a hosted prompt.
                said = self._speak_local(name, out.result)
                break

            # Feed the result back using the REAL tool-calling protocol: an assistant
            # message carrying the tool_calls, then a `tool` message keyed by
            # tool_call_id. The first version faked this with a plain user message and
            # the model never registered that its call had been answered - it called
            # get_weather four times in a row and hit the step cap. The id is the part
            # that closes the loop.
            if recovered:
                # The model wrote this call as prose rather than using the API, so
                # replying with a `tool` message keyed to an id it never issued means
                # nothing to it - it just re-emits the same call. Answer in the register
                # it actually used.
                scratch.append({"role": "user",
                                "content": f"Result of {name}: {str(out.result)[:1200]}. "
                                           f"Now answer the question in plain speech."})
            else:
                scratch += [
                    {
                        "role": "assistant",
                        "content": said or None,
                        "tool_calls": [{
                            "id": call.id,
                            "type": "function",
                            "function": {"name": name,
                                         "arguments": call.function.arguments or "{}"},
                        }],
                    },
                    {"role": "tool", "tool_call_id": call.id,
                     "content": str(out.result)[:2000]},
                ]
        else:
            # Steps exhausted. Asked for something it has no tool for, a model will keep
            # trying plausible-sounding tools until the cap - and the user should never
            # see the cap. One final call with NO tools attached forces it to say what
            # it actually can and cannot do, in its own voice.
            # (A speculative answer never enters the loop, so exhaustion cannot apply
            # to it - without this guard, range(0) falls straight through to here and
            # the wrap-up would overwrite an answer that already exists.)
            if not answered_early:
                try:
                    _c, said, choice, first_ms = self.router.chat_with_tools(
                        self._messages(scratch + [{
                            "role": "user",
                            "content": "You have no tool for this. Tell the user plainly "
                                       "what you cannot do, in one sentence, in your own "
                                       "voice.",
                        }]),
                        [], task=Task.CHAT,
                    )
                except NoProviderAvailable:
                    said = "I can't do that one."

        said = self._never_speak_json(said, text)
        # What goes into the history goes to a hosted model with the NEXT question. A note or
        # reminder read out from this PC was going along with it, one turn late.
        keep = "(Read them something private, on this PC.)" \
            if any(s.tool in LOCAL_ONLY and s.ok for s in steps) else said

        # Volunteer things without being asked. A due reminder that waits for you to ask
        # "any reminders?" is not a reminder.
        extras = [f"By the way, {d}." for d in self._due_reminders()]
        if self.suggest_skill:
            extras.append(self.suggest_skill)
            self.suggest_skill = None
        if extras:
            said = said + " " + " ".join(extras)

        self.history.append({"role": "assistant", "content": keep})
        # Trim AFTER appending so the reply is kept and the oldest turns fall off.
        # This is what keeps cost per exchange flat instead of creeping upward.
        self.history = trim_history(self.history, max_turns=self.max_turns,
                                    max_tokens=self.max_history_tokens)
        tokens_in = sum(count_tokens(m["content"]) for m in self._messages())
        # "acted" vs "spoke" is the distinction the whole table is built around: tools
        # attached and unused is a different failure from tools never offered.
        self._record(text, task=task.value,
                     outcome=("acted" if any(s.ok for s in steps)
                              else "no_provider" if choice is None else "spoke"),
                     steps=steps, choice=choice, first_ms=first_ms, started=started,
                     schemas_n=len(tools), tokens_in=tokens_in)
        return TurnResult(said, steps, choice, first_ms, tokens_in=tokens_in)

    # ---------- proactivity ----------

    def greeting(self) -> str | None:
        """What to say when a session opens, before being spoken to.

        This is the moment continuity becomes audible. An assistant that opens with
        "How can I help you today?" has told you it does not know who you are. One that
        opens with what you were doing last time has.

        Costs nothing: no model call, just memory and the reminder table.
        """
        if not self.memory:
            return None
        bits: list[str] = []
        name = self.memory.name()
        last = self.memory.last_episode()

        if last:
            when, _, what = last.text.partition(": ")
            today = datetime.now().strftime("%Y-%m-%d")
            lead = "Earlier" if when == today else "Last time"
            bits.append(f"{lead} you were {what.strip()}.")
        elif name:
            bits.append(f"Hello {name}.")

        # Reminders, said the way a person would say them.
        #
        # The first version emitted one sentence per reminder and Nimbus opened a real
        # session with: "Reminder: Wake up. Reminder: Nudge. Reminder: Nudge. Reminder:
        # email priya. Reminder: Email Priya. Reminder: break up is over, need to relax
        # and get better." Six sentences, two of them duplicates that differed only in
        # capitalisation, and the last one personal - delivered in the same flat tone as
        # "Nudge".
        #
        # Nobody greets anyone like that. Three fixes, all about restraint:
        #   deduplicate case-insensitively, because "email priya" and "Email Priya" are
        #     the same thing said twice;
        #   say at most TWO out loud and COUNT the rest, because a spoken list longer
        #     than two is not heard, it is endured;
        #   join them as one sentence rather than a stack of "Reminder:" prefixes.
        due = self._due_reminders()
        seen: set[str] = set()
        unique = []
        for d in due:
            key = " ".join(d.lower().split()).rstrip(".")
            if key and key not in seen:
                seen.add(key)
                unique.append(d.rstrip("."))

        if unique:
            spoken = unique[:2]
            rest = len(unique) - len(spoken)
            line = " and ".join(spoken) if len(spoken) > 1 else spoken[0]
            if rest:
                line += f", and {rest} more" if rest > 1 else ", and one more"
            bits.append(f"You wanted reminding: {line}.")

        return " ".join(bits) or None

    def _due_reminders(self) -> list[str]:
        """Reminders that have come due. Checked every turn AND at session open.

        Real proactivity does not need a background process to start being useful: the
        next time the person speaks is a perfectly good moment to say "that reminder you
        set has come due". The tray (M4) makes it timely; this makes it exist.
        """
        try:
            out = self.executor.execute("due_reminders", {})
            return list(out.result or []) if out.ok else []
        except Exception:  # noqa: BLE001 - never let a reminder check break a turn
            return []

    def cut_short(self, said: str, got_out: str) -> None:
        """They talked over a reply. Remember only what was spoken aloud, or the next answer
        will lean on something nobody heard."""
        last = self.history[-1] if self.history else {}
        if last.get("role") == "assistant" and last.get("content") == said:
            last["content"] = f"{got_out}... (They interrupted here and did not hear the rest.)".lstrip(". ")

    def close(self, summary: str | None = None) -> None:
        """Store what this session was about, so the next one can open knowing.

        Summarised from the conversation without a model call: the first thing the
        person actually asked for is a better session title than anything generated,
        and it costs nothing.
        """
        if not self.memory:
            return
        if summary is None:
            firsts = [m["content"] for m in self.history if m["role"] == "user"]
            if not firsts:
                return
            # QUOTE it rather than paraphrase. Stripping the question word produced
            # "asking about time is it" from "what time is it" - grammar that no
            # rewriting rule survives for long. A quote is always well-formed.
            summary = 'asking "' + firsts[0].strip().rstrip("?.")[:80] + '"'
        self.memory.add_episode(summary)

    def reset(self) -> None:
        self.history.clear()
