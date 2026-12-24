"""The router — picks which brain answers, then survives it saying no.

Two jobs, in this order:

  1. TASK-AWARE. What kind of thinking does this need? A reminder needs reliable
     tool calling; "plan my week" needs depth; "hey" needs speed. The route table
     in config/models.yaml encodes that, and a `deep` task is sent to the deep
     tier even when the fast tier has headroom - otherwise "switches models based
     on the task" is just a quota fallback wearing a costume.

  2. QUOTA-AWARE. Every candidate is checked against the ledger, and a live
     429/402 marks that provider+model exhausted immediately and moves on. With
     $0-forever as a hard constraint, running dry is a designed mode, not an error.

Every provider here is OpenAI-compatible, which is why one client shape reaches
Groq, NVIDIA NIM, OpenRouter, Mistral and local Ollama alike.
"""

from __future__ import annotations

import contextvars
import logging
import os
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import httpx
import yaml
from dotenv import load_dotenv

from .compress import compress_messages, count_tokens
from .deadline import clip_to_sentence
from .deadline import current as current_deadline
from .ledger import Ledger
from .tasks import Task, classify

log = logging.getLogger("nimbus.router")

ROOT = Path(__file__).resolve().parents[1]

# Which .env var holds each provider's key. Keys live in .env (gitignored) or
# Windows Credential Manager - never in config, never in the repo.
KEY_VARS = {
    "groq": "GROQ_API_KEY",
    "nvidia_nim": "NVIDIA_NIM_KEY",
    "google_ai_studio": "GOOGLE_AI_STUDIO_KEY",
    "openrouter": "OPENROUTER_KEY",
    "mistral": "MISTRAL_API_KEY",
    "ollama_local": None,      # local server, no key
    "ollama_cloud": "OLLAMA_API_KEY",   # the HOSTED service - different thing, needs one
    "anthropic": "ANTHROPIC_API_KEY",   # paid; also needs NIMBUS_ALLOW_PAID=1
}

# Providers that cost real money. A key alone is not consent: someone may have an
# Anthropic key in .env for a different project entirely, and a voice assistant that
# starts billing it because it happened to be there is a bug, not a feature.
PAID_PROVIDERS = {"anthropic"}


class NoProviderAvailable(RuntimeError):
    """Every candidate for this task is keyless, exhausted, or failing."""


@dataclass(frozen=True)
class Choice:
    provider: str
    model: str
    task: Task
    base_url: str
    reason: str


@dataclass
class Answer:
    text: str
    choice: Choice
    first_token_ms: float
    total_ms: float
    attempts: list[str]
    cut_short: bool = False   # the deadline fired; this is a partial answer


def _spoke_instead(e: Exception) -> str | None:
    """What the model said when it was told to call a tool and talked instead.

    Groq reports that as an HTTP 400 with the words tucked inside. Plain speech only:
    the same field also carries malformed tool calls, which must never be read aloud.
    """
    body = getattr(e, "body", None)
    body = body.get("error", body) if isinstance(body, dict) else None
    if not isinstance(body, dict) or body.get("code") != "tool_use_failed":
        return None
    said = str(body.get("failed_generation") or "").strip()
    return said if said and not any(c in said for c in "{}<>[]") else None


class Router:
    def __init__(self, *, caps_path: Path | None = None, models_path: Path | None = None,
                 ledger: Ledger | None = None) -> None:
        # override=True: .env is the declared source of truth. A stale OS-level
        # key silently shadowing it cost an afternoon of false 401s once already.
        load_dotenv(ROOT / ".env", override=True)
        self.caps = yaml.safe_load((caps_path or ROOT / "config/caps.yaml").read_text())
        self.models = yaml.safe_load((models_path or ROOT / "config/models.yaml").read_text())
        self.ledger = ledger or Ledger()
        self._clients: dict[str, Any] = {}
        self._touched = float("-inf")
        self.tokens_saved = 0     # cumulative, for the "$0 spent" counter in the M6 HUD

    # ---------- provider plumbing ----------

    def key_for(self, provider: str) -> str | None:
        # `.get()` returns None both for "keyless by design" and "provider I forgot to
        # list", and those must not mean the same thing - the second one would report a
        # provider as available and then send requests with no credentials. Membership
        # is checked first so only a DECLARED None means keyless.
        if provider not in KEY_VARS:
            log.warning("provider %s is not in KEY_VARS - treating as unavailable", provider)
            return None
        # A paid provider needs BOTH a key and an explicit switch. Without the switch
        # it is invisible to the router, exactly as if no key existed - which is the
        # behaviour that keeps $0-forever true by default rather than by discipline.
        if provider in PAID_PROVIDERS and os.environ.get("NIMBUS_ALLOW_PAID") != "1":
            return None
        var = KEY_VARS[provider]
        if var is None:
            return "local"  # local ollama needs no key; sentinel keeps the checks uniform
        return os.environ.get(var) or None

    def available(self, provider: str) -> bool:
        return self.key_for(provider) is not None

    def warm_local(self) -> None:
        """Pin the local model in VRAM so it is never cold on the critical path.

        Ollama unloads a model after five idle minutes. Measured on this machine:
        a warm classifier call is ~3s, a cold one is 17,113ms - and the classifier
        runs on EVERY turn, before Nimbus decides whether to act. So any conversation
        with a five-minute gap in it, which is to say any real conversation, pays
        seventeen seconds of silence for the privilege of asking what time it is.

        keep_alive=-1 holds it resident. This is a startup step rather than a note in
        a README because the last thing that depended on someone remembering to run a
        command by hand was the local model itself, and it was missing for days.

        Fire-and-forget: it runs in a thread and swallows its errors. A warm-up that
        can delay or break startup is worse than a cold model.
        """
        import threading

        def _serve_if_down(base: str) -> None:
            """Start the Ollama service if nothing is listening.

            The local floor has now failed twice for two different reasons - once the
            model was never pulled, once the service simply was not running - and both
            times it took a debugging session to notice, because the failure is silent
            and the classifier degrades quietly. A floor that depends on someone having
            remembered to start an app is not a floor.

            Only ever starts a service the user already installed, and only when the
            port is dead. If it is not installed this fails and we carry on hosted.
            """
            import shutil
            import subprocess

            root = base.rstrip("/").removesuffix("/v1")
            try:
                httpx.get(root + "/api/tags", timeout=3)
                return                                    # already up, nothing to do
            except Exception:  # noqa: BLE001
                pass
            exe = shutil.which("ollama")
            if not exe:
                log.warning("ollama is not on PATH - no local floor this session")
                return
            log.warning("ollama service is down; starting it")
            try:
                subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
            except Exception as e:  # noqa: BLE001
                log.warning("could not start ollama: %s", e)
                return
            for _ in range(15):                           # up to ~30s, it is a cold service
                time.sleep(2)
                try:
                    httpx.get(root + "/api/tags", timeout=3)
                    log.warning("ollama service is up")
                    return
                except Exception:  # noqa: BLE001
                    continue
            log.warning("ollama did not come up in 30s")

        def _pin() -> None:
            for provider in self.models.get("tiers", {}).get("local", []):
                model = self.caps["providers"][provider].get("pinned_model")
                base = self.caps["providers"][provider]["base_url"]
                if not model:
                    continue
                _serve_if_down(base)
                try:
                    # The native /api/chat endpoint, not the OpenAI-compatible one:
                    # keep_alive is an Ollama concept and the compatible layer drops it.
                    httpx.post(base.rstrip("/").removesuffix("/v1") + "/api/chat",
                               json={"model": model, "keep_alive": -1, "stream": False,
                                     "messages": [{"role": "user", "content": "hi"}],
                                     "options": {"num_predict": 1}},
                               timeout=120)
                except Exception as e:  # noqa: BLE001
                    log.warning("could not pin %s/%s: %s", provider, model, e)

        threading.Thread(target=_pin, daemon=True).start()

    def _forbidden(self, model: str) -> bool:
        """Block proprietary models proxied through a free provider. NIM's catalog
        includes ~anthropic/claude-*, ~openai/gpt-*, ~x-ai/grok-* - the likeliest
        things to burn paid credits, and $0-forever is a hard constraint."""
        return any(model.startswith(p) for p in self.models.get("forbidden_prefixes", []))

    def tier_of(self, provider: str) -> str:
        for tier, members in self.models.get("tiers", {}).items():
            if provider in members:
                return tier
        return "deep"

    def timeout_for(self, provider: str) -> float:
        """A voice assistant must never hang. meta/llama-3.3-70b on NIM read-timed
        out at 180s and the OpenAI client's default is 600s - either would mean
        Nimbus silently freezing mid-conversation. Past the ceiling we treat it as
        a failure and move to the next candidate, which is always better than silence.

        NOTE: this is an INACTIVITY timeout, not a deadline. httpx applies it per
        socket read, so a stream that keeps trickling never trips it however long it
        runs. That is not a hypothetical - see deadline_for()."""
        return float(self.models.get("timeouts_s", {}).get(self.tier_of(provider), 15))

    def deadline_for(self, provider: str) -> float:
        """The wall-clock budget for a whole answer. This is the guard that was
        missing, and its absence is measurable in traces.db:

            fast-tier turn, timeouts_s.fast = 8      first token   407ms
                                                      total       33406ms

        Thirty-three seconds under an eight-second timeout, because every individual
        chunk arrived inside the read window - the connection never stalled long
        enough to fail, it just dribbled. Nothing was broken, so nothing fired, and
        Nimbus stood there talking for half a minute.

        A speaking assistant has a budget an API client does not: a partial sentence
        at four seconds beats a perfect paragraph at thirty-three, because by then
        the person has repeated themselves or walked off. So the deadline STOPS
        READING and speaks what it has. It never fails over - a second provider
        would only spend the budget twice."""
        cfg = self.models.get("deadlines_s", {})
        return float(cfg.get(self.tier_of(provider), cfg.get("default", 6.0)))

    def _client(self, provider: str):
        """One client per provider, reused. A fresh client means a fresh TLS
        handshake, which measured ~1.7s on the first call - the entire latency
        budget spent on connection setup."""
        if provider not in self._clients:
            from openai import DefaultHttpxClient, OpenAI

            base = self.caps["providers"][provider]["base_url"]
            key = self.key_for(provider)
            self._clients[provider] = OpenAI(
                base_url=base, api_key=key or "none",
                timeout=self.timeout_for(provider), max_retries=0,
                # The default forgets an idle connection after 5 seconds, so nearly
                # every spoken turn paid for a new handshake.
                http_client=DefaultHttpxClient(limits=httpx.Limits(
                    max_connections=100, max_keepalive_connections=20,
                    keepalive_expiry=120.0)),
            )
        return self._clients[provider]

    def touch(self) -> None:
        """Open the connection the next answer will probably use. Returns at once.

        Called when someone starts to speak. Lists models: no tokens, and nothing about
        the person in it. Failure means nothing; the real call will find out.
        """
        now = time.monotonic()
        if now - self._touched < 60:
            return
        self._touched = now

        def run() -> None:
            for provider in {next((c["provider"] for c in self.candidates(t)
                                   if self.available(c["provider"])), None)
                             for t in (Task.CHAT, Task.COMMAND)} - {None}:
                try:
                    self._client(provider).with_options(timeout=3.0).models.list()
                except Exception as e:  # noqa: BLE001
                    log.debug("could not open %s early: %s", provider, type(e).__name__)

        threading.Thread(target=run, daemon=True, name="touch").start()

    def _timed_client(self, provider: str):
        """The shared client, narrowed to whatever the turn has left.

        with_options() reuses the connection pool, so this keeps the ~1.7s TLS saving
        that made _client a cache in the first place - it only changes the clock. The
        point is that the LAST call in a turn cannot be given the same generous
        allowance as the first: by then most of the person's patience is already spent.
        """
        want = self.timeout_for(provider)
        dl = current_deadline()
        if dl is None:
            return self._client(provider)
        return self._client(provider).with_options(timeout=dl.slice_for(want))

    # Google refuses (400) a history holding a function call it did not sign, so a turn
    # that began on Groq could never finish on Gemini: the fallback was dead exactly
    # when it was needed. This is Google's documented placeholder for calls that came
    # from another model. Only Google gets it; it means nothing to anyone else.
    _GOOGLE_UNSIGNED = {"google": {"thought_signature": "skip_thought_signature_validator"}}

    @classmethod
    def _messages_for(cls, provider: str, messages: list[dict]) -> list[dict]:
        """The same conversation, in the shape this provider accepts. Never mutates."""
        if provider != "google_ai_studio":
            return messages
        return [
            {**m, "tool_calls": [{"extra_content": cls._GOOGLE_UNSIGNED, **c}
                                 for c in m["tool_calls"]]} if m.get("tool_calls") else m
            for m in messages]

    def _bounded(self, fn, provider: str):
        """Run one blocking SDK call under a WALL clock, not a read clock.

        httpx's timeout is per socket read; a chunked response resets it forever, and
        that is not theory - a "fast" non-streamed call ran 16.7s under a 12s budget
        tonight, and a streamed one ran 33s under 8 last week. Same bug, two coats.
        Streaming calls are cut inside their chunk loop; non-streamed calls have no
        loop, so the bound goes around the whole call: a worker thread we stop
        waiting for. The thread itself dies with its connection - what matters is
        that the PERSON is no longer attached to it.
        """
        from concurrent.futures import TimeoutError as FutTimeout

        dl = current_deadline()
        if dl is None:
            return fn()
        wall = dl.slice_for(self.timeout_for(provider)) + 0.5   # grace for teardown
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            return pool.submit(fn).result(timeout=wall)
        except FutTimeout:
            raise TimeoutError(f"{provider}: exceeded {wall:.1f}s wall clock") from None
        finally:
            pool.shutdown(wait=False)

    def extras(self, provider: str) -> dict[str, Any]:
        """Per-provider request fields from caps.yaml `request_extras`.

        Exists because of one measured failure (2026-12-19): Qwen3.5 on Ollama's
        OpenAI endpoint THINKS by default - 33s and an EMPTY reply inside max_tokens,
        so the local floor answered nothing at all. `reasoning_effort: none` took the
        same call to 0.9s with a real answer. Provider quirks belong in config, next to
        the provider, not as if-statements scattered through the call sites.
        """
        extra = self.caps["providers"].get(provider, {}).get("request_extras")
        return dict(extra) if isinstance(extra, dict) else {}

    def _caps_for(self, provider: str) -> dict | None:
        caps = self.caps["providers"].get(provider, {}).get("caps")
        return caps if isinstance(caps, dict) else None

    # ---------- routing ----------

    def candidates(self, task: Task) -> Iterable[dict]:
        return self.models["routes"].get(task.value, [])

    def eligible(self, task: Task, attempts: list[str]) -> Iterable[Choice]:
        """Yield the models worth trying, and RECORD why each of the others was not.

        The skip conditions used to be duplicated byte-for-byte in two methods, and
        both `continue`d in silence. So when everything failed the error named only the
        models that were actually tried - "no provider served tools for task=chat:
        groq/llama-3.1-8b-instant" - while three other candidates had been passed over
        for reasons nobody could see. GATE-M2 found it by pulling a key and getting an
        error that described one attempt out of four.

        A router that cannot say why it declined to use something is unfixable the day
        it stops working, which is exactly the day the $0 thesis depends on it.
        """
        for cand in self.candidates(task):
            provider, model = cand["provider"], cand["model"]
            if self._forbidden(model):
                attempts.append(f"{provider}/{model}: forbidden")
                continue
            if not self.available(provider):
                attempts.append(f"{provider}/{model}: no key")
                continue
            if not self.ledger.has_headroom(provider, model, self._caps_for(provider)):
                why = "exhausted" if self.ledger.is_exhausted(provider, model) else "over cap"
                attempts.append(f"{provider}/{model}: {why}")
                continue
            yield Choice(provider, model, task,
                         self.caps["providers"][provider]["base_url"],
                         f"task={task.value}")

    def choose(self, text: str, *, task: Task | None = None) -> Choice:
        """Pick the best eligible brain for this utterance. Never calls an LLM."""
        task = task or classify(text)
        skipped: list[str] = []

        for cand in self.candidates(task):
            provider, model = cand["provider"], cand["model"]
            if self._forbidden(model):
                skipped.append(f"{model}(forbidden)")
                continue
            if not self.available(provider):
                skipped.append(f"{provider}(no key)")
                continue
            if not self.ledger.has_headroom(provider, model, self._caps_for(provider)):
                skipped.append(f"{provider}(no quota)")
                continue
            why = f"task={task.value}"
            if skipped:
                why += f"; skipped {', '.join(skipped)}"
            return Choice(provider, model, task, self.caps["providers"][provider]["base_url"], why)

        raise NoProviderAvailable(
            f"no provider for task={task.value}; tried: {', '.join(skipped) or 'nothing configured'}"
        )

    # ---------- calling ----------

    def _budget_allows(self, attempts: list[str], provider: str, model: str) -> bool:
        """Should we spend what is left on ANOTHER provider?

        Failover is not free, and its cost is paid by someone standing there waiting.
        A turn that has already spent its budget on two dead providers should answer
        badly rather than keep the person waiting for an answer that might be good -
        so the ladder stops here and the caller degrades. Unbudgeted callers (evals,
        spec search, batch) are never cut off: nobody is waiting on those.
        """
        dl = current_deadline()
        if dl is None or dl.worth_another_provider():
            return True
        attempts.append(f"{provider}/{model}: skipped, out of time")
        log.info("deadline: not failing over to %s/%s, %.1fs left",
                 provider, model, dl.remaining_s())
        return False

    def ask(self, text: str, *, system: str | None = None, task: Task | None = None,
            max_tokens: int = 200, stream: bool = True) -> Answer:
        """Route, call, and fail over. Returns the first answer that works."""
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": text}]
        return self.answer(messages, task=task or classify(text),
                           max_tokens=max_tokens, stream=stream)

    def answer(self, messages: list[dict], *, task: Task, max_tokens: int = 200,
               stream: bool = True, on_opening=None) -> Answer:
        """ask() for a full message list - and STREAMED, which is the safety property.

        A non-streamed call is a deadline blind spot: one blocking SDK call with no
        loop inside it to check the clock, bounded only by httpx's per-read timeout,
        which a chunked response resets indefinitely. Measured tonight: a 16.7-second
        "fast" call under a 12-second budget, invisible until it returned. Streaming
        turns that one opaque wait into a chunk loop the deadline can actually cut.

        `on_opening` gets the first full sentence as soon as it has been written.
        """
        attempts: list[str] = []
        last_error: Exception | None = None

        for cand in self.candidates(task):
            provider, model = cand["provider"], cand["model"]
            if not self.available(provider):
                attempts.append(f"{provider}: no key")
                continue
            if not self.ledger.has_headroom(provider, model, self._caps_for(provider)):
                attempts.append(f"{provider}/{model}: no headroom")
                continue
            if not self._budget_allows(attempts, provider, model):
                break

            choice = Choice(provider, model, task,
                            self.caps["providers"][provider]["base_url"], f"task={task.value}")
            try:
                return self._call(choice, messages, max_tokens, stream, attempts, on_opening)
            except Exception as e:  # noqa: BLE001 - any provider failure means try the next one
                last_error = e
                status = getattr(getattr(e, "response", None), "status_code", None)
                self.ledger.record(provider, model, task=task.value, ok=False, status=status)
                if status in (429, 402):
                    retry = _retry_after(e)
                    self.ledger.mark_exhausted(provider, model, retry_after_s=retry,
                                               reason=f"HTTP {status}")
                    attempts.append(f"{provider}/{model}: {status} exhausted")
                else:
                    attempts.append(f"{provider}/{model}: {type(e).__name__}"); log.debug("%s/%s failed: %s", provider, model, str(e)[:400])

        raise NoProviderAvailable(
            f"all candidates failed for task={task.value}: {'; '.join(attempts)}"
        ) from last_error

    def chat_with_tools(self, messages: list[dict], tools: list[dict], *,
                        task: Task | None = None, max_tokens: int = 300,
                        force_tool: bool = False
                        ) -> tuple[list, str, Choice, float]:
        """Message-list variant, for the agent loop.

        ask_with_tools() takes a single utterance and cannot carry conversation history
        or intermediate tool results, so it can never chain. This is the same routing
        and failover, with a full message list.
        """
        task = task or Task.COMMAND
        attempts: list[str] = []
        last_error: Exception | None = None
        messages, comp = compress_messages(messages)
        if comp.saved > 0:
            self.tokens_saved += comp.saved

        # Tools are only ever attached now when the gate has decided this is an action,
        # and that gate measures ZERO false positives on the 100-utterance corpus. So
        # requiring a call is safe, and it fixes the opposite failure: with tools merely
        # offered, the model declined 23 times out of 40 - "hit pause", "fire up
        # spotify", "what's the time" all went unanswered. Precision earned by the gate
        # is spent here on recall.
        def call(choice: Choice):
            kw: dict[str, Any] = {}
            if force_tool or self.tier_of(choice.provider) == "local":
                kw["tool_choice"] = "required"
            return self._timed_client(choice.provider).chat.completions.create(
                model=choice.model, messages=self._messages_for(choice.provider, messages),
                tools=tools, max_tokens=max_tokens, **kw, **self.extras(choice.provider))

        # A slow provider is not cancelled, it is JOINED: past failover_after_s the next
        # one starts alongside it and the first answer wins. Trying them strictly in
        # turn let one 8.5s stall eat a 12s budget (measured 2026-12-22); cutting each
        # off early instead threw away answers that were a second from arriving.
        # Racing is safe because a model call only PROPOSES a tool - the executor runs
        # the winner's, once. Without a deadline nobody is waiting, so it stays serial.
        dl = current_deadline()
        hedge_s = float(self.models.get("failover_after_s", 2.5)) if dl else None
        queue = list(self.eligible(task, attempts))
        running: dict[Any, tuple[Choice, float]] = {}
        spoken: tuple[str, Choice, float] | None = None
        pool = ThreadPoolExecutor(max_workers=max(1, len(queue)))
        try:
            launch = True
            while True:
                if launch and queue:
                    choice = queue[0]
                    if self._budget_allows(attempts, choice.provider, choice.model):
                        queue.pop(0)
                        fut = pool.submit(contextvars.copy_context().run, self._bounded,
                                          lambda c=choice: call(c), choice.provider)
                        running[fut] = (choice, time.perf_counter())
                    else:
                        queue.clear()
                if not running:
                    break
                limit = hedge_s if queue else None
                if dl is not None:
                    left = max(0.0, dl.remaining_s())
                    limit = left if limit is None else min(limit, left)
                done, _ = wait(running, timeout=limit, return_when=FIRST_COMPLETED)
                if not done and not queue:
                    attempts += [f"{c.provider}/{c.model}: out of time"
                                 for c, _t in running.values()]
                    break
                launch = True       # one finished badly, or all are slow: bring in another
                for fut in done:
                    choice, t0 = running.pop(fut)
                    provider, model = choice.provider, choice.model
                    ms = (time.perf_counter() - t0) * 1000
                    try:
                        msg = fut.result().choices[0].message
                    except Exception as e:  # noqa: BLE001
                        last_error = e
                        status = getattr(getattr(e, "response", None), "status_code", None)
                        self.ledger.record(provider, model, task=task.value, ok=False,
                                           status=status)
                        if status in (429, 402):
                            self.ledger.mark_exhausted(provider, model,
                                                       retry_after_s=_retry_after(e),
                                                       reason=f"HTTP {status}")
                        said = _spoke_instead(e)
                        if said and spoken is None:
                            spoken = (said, choice, ms)
                        attempts.append(f"{provider}/{model}: {type(e).__name__}")
                        log.debug("%s/%s failed: %s", provider, model, str(e)[:400])
                        continue
                    self.ledger.record(provider, model, task=task.value, ok=True,
                                       status=200, latency_ms=ms)
                    text = (msg.content or "").strip()
                    if not msg.tool_calls and not text:
                        # Spent its tokens thinking and said nothing. Not an answer.
                        attempts.append(f"{provider}/{model}: empty reply")
                        continue
                    return (msg.tool_calls or [], text, choice, ms)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        if spoken is not None:
            # Nobody called a tool, but one of them had something to say ("which song?").
            # That is a better answer than an apology.
            return ([], *spoken)
        raise NoProviderAvailable(
            f"no provider served tools for task={task.value}: {'; '.join(attempts)}"
        ) from last_error

    def ask_with_tools(self, text: str, tools: list[dict], *, system: str | None = None,
                       task: Task | None = None, max_tokens: int = 300) -> tuple[list, str, Choice]:
        """Route, attach tool definitions, and return (tool_calls, text, choice).

        Not streamed: a tool call is only useful once it is complete, so streaming
        buys nothing here and complicates parsing. The spoken reply that FOLLOWS the
        tool result is what gets streamed, on the fast tier.
        """
        task = task or classify(text)
        attempts: list[str] = []
        last_error: Exception | None = None

        for choice in self.eligible(task, attempts):
            provider, model = choice.provider, choice.model
            try:
                t0 = time.perf_counter()
                kw: dict[str, Any] = {}
                # Rung 1 of the fallback ladder: constrain the local tier's decoding.
                # Measured on qwen2.5:3b - unconstrained it produced a tool call on
                # 62.5% of utterances; forcing a choice took it to 80%, which is the
                # local gate. Hosted models are left free: they are accurate enough
                # that forcing a call would make them invent one for pure chat.
                if self.tier_of(provider) == "local":
                    kw["tool_choice"] = "required"
                r = self._bounded(
                    lambda: self._timed_client(provider).chat.completions.create(
                        model=model,
                        messages=([{"role": "system", "content": system}] if system else [])
                        + [{"role": "user", "content": text}],
                        tools=tools, max_tokens=max_tokens, **kw, **self.extras(provider),
                    ), provider)
                msg = r.choices[0].message
                self.ledger.record(provider, model, task=task.value, ok=True, status=200,
                                   latency_ms=(time.perf_counter() - t0) * 1000)
                return (msg.tool_calls or [], (msg.content or "").strip(), choice)
            except Exception as e:  # noqa: BLE001
                last_error = e
                status = getattr(getattr(e, "response", None), "status_code", None)
                self.ledger.record(provider, model, task=task.value, ok=False, status=status)
                if status in (429, 402):
                    self.ledger.mark_exhausted(provider, model, retry_after_s=_retry_after(e),
                                               reason=f"HTTP {status}")
                attempts.append(f"{provider}/{model}: {type(e).__name__}"); log.debug("%s/%s failed: %s", provider, model, str(e)[:400])

        raise NoProviderAvailable(
            f"no provider served tools for task={task.value}: {'; '.join(attempts)}"
        ) from last_error

    def _call(self, choice: Choice, messages: list[dict],
              max_tokens: int, stream: bool, attempts: list[str],
              on_opening=None) -> Answer:
        # Compress before sending. A no-op on short utterances by design - the saving
        # on 6 tokens is a rounding error and the risk of changing what the user meant
        # is not. It earns its place on the summarize class, where pasted text arrives.
        messages, comp = compress_messages(messages)
        if comp.saved > 0:
            self.tokens_saved += comp.saved
            attempts.append(f"compressed {comp.tokens_before}->{comp.tokens_after} tok")

        t0 = time.perf_counter()
        first_ms = 0.0
        parts: list[str] = []
        cut = False

        dl = current_deadline()
        want = self.deadline_for(choice.provider)
        client = self._timed_client(choice.provider)

        if stream:
            # The loop that was unbounded. Every chunk arrived inside the read window,
            # so httpx never complained, and the turn ran to 33s under an 8s timeout.
            # Now each chunk is also a chance to ask whether this is still worth
            # waiting for.
            s = client.chat.completions.create(
                model=choice.model, messages=messages, max_tokens=max_tokens, stream=True,
                **self.extras(choice.provider),
            )
            try:
                for chunk in s:
                    delta = chunk.choices[0].delta.content or ""
                    if delta and not first_ms:
                        first_ms = (time.perf_counter() - t0) * 1000
                    parts.append(delta)
                    if on_opening and (m := _OPENING.match("".join(parts))):
                        on_opening(m[1])
                        on_opening = None
                    over = (dl.expired() if dl
                            else (time.perf_counter() - t0) > want)
                    if over and parts:
                        cut = True
                        break
            finally:
                # Stop the transfer rather than letting it drain in the background.
                # Abandoning a generator without closing it holds the connection open
                # and the next turn pays for it.
                close = getattr(s, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:  # noqa: BLE001
                        pass
            reply = "".join(parts).strip()
            if on_opening and reply and not cut:
                on_opening(reply)
            if cut:
                reply = clip_to_sentence(reply)
                log.info("deadline: answered from %d chars after %.1fs on %s/%s",
                         len(reply), (time.perf_counter() - t0), choice.provider,
                         choice.model)
                attempts.append(f"{choice.provider}/{choice.model}: cut at deadline")
        else:
            r = client.chat.completions.create(
                model=choice.model, messages=messages, max_tokens=max_tokens,
                **self.extras(choice.provider),
            )
            reply = (r.choices[0].message.content or "").strip()
            first_ms = (time.perf_counter() - t0) * 1000

        total_ms = (time.perf_counter() - t0) * 1000
        self.ledger.record(choice.provider, choice.model, task=choice.task.value,
                           ok=True, status=200, latency_ms=total_ms)
        if not cut:
            attempts.append(f"{choice.provider}/{choice.model}: ok")
        return Answer(reply, choice, first_ms, total_ms, attempts, cut_short=cut)


# A finished first sentence: the mark must be followed by a space, or 3.14 ends one.
_OPENING = re.compile(r"\s*(\S.{2,}?[.!?])\s", re.S)


def _retry_after(exc: Exception) -> float | None:
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    for key in ("retry-after", "x-ratelimit-reset-requests"):
        raw = headers.get(key)
        if raw:
            try:
                return float(str(raw).rstrip("s"))
            except ValueError:
                continue
    return None
