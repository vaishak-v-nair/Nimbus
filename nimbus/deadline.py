"""A wall-clock budget for one spoken turn, shared by every call inside it.

WHY THIS EXISTS, in one measurement from traces.db:

    fast-tier turn      timeouts_s.fast = 8s
    first token                    407 ms
    total                       33 406 ms

Thirty-three seconds under an eight-second timeout. Nothing was broken, so nothing
fired. The timeout Nimbus configures is httpx's, and httpx applies it PER SOCKET
READ - a stream that keeps dribbling never stalls long enough to fail, and a turn that
makes four model calls gets four separate eight-second allowances that nothing adds up.
The guard was per-request; the person is waiting on the turn.

    A TIMEOUT ASKS "IS THIS CONNECTION STUCK?"   A DEADLINE ASKS "IS THIS STILL WORTH
    WAITING FOR?"  Only the second question has the human in it.

So the budget belongs to the turn, and every provider call, retry and failover step
draws from the same clock. Two consequences, both deliberate:

  IT DEGRADES, IT DOES NOT FAIL.  Past the deadline Nimbus stops reading and says what
  it has. For a voice assistant a short answer at four seconds beats a better one at
  thirty-three, because by then the person has repeated themselves or walked away. An
  API client would rather wait and be correct. A voice in a room would not.

  IT RESERVES ENOUGH TO SPEAK.  The loop stops early, keeping a slice back for the
  closing sentence. A budget spent entirely on deciding leaves nothing to answer with,
  which converts a slow turn into a silent one - strictly worse, and the exact trap
  that a naive deadline falls into.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

# contextvar rather than an attribute on Router: the router is shared, and a budget
# that leaks from one turn into the next would be an intermittent bug of the worst
# kind - one that only appears under load and never in a test.
_current: ContextVar["Deadline | None"] = ContextVar("nimbus_deadline", default=None)


@dataclass
class Deadline:
    limit_s: float
    started: float = field(default_factory=time.perf_counter)
    # Kept back for the closing sentence. The loop must stop while there is still
    # time to speak; see the module docstring.
    reserve_s: float = 1.5
    fired: bool = False

    def elapsed_s(self) -> float:
        return time.perf_counter() - self.started

    def remaining_s(self, *, reserve: bool = False) -> float:
        left = self.limit_s - self.elapsed_s() - (self.reserve_s if reserve else 0.0)
        return max(0.0, left)

    def expired(self, *, reserve: bool = False) -> bool:
        out = self.remaining_s(reserve=reserve) <= 0.0
        if out:
            self.fired = True
        return out

    def slice_for(self, want_s: float, *, floor_s: float = 0.75) -> float:
        """How long a single call may take: never more than the budget has left.

        Floored rather than zeroed. Handing httpx a timeout of 0 means "fail
        instantly", which turns an over-budget turn into an error - and an error is
        not what a person standing there needs. A doomed-but-brief attempt can still
        return a usable sentence.
        """
        return max(floor_s, min(want_s, self.remaining_s()))

    def worth_another_provider(self, *, need_s: float = 2.0) -> bool:
        """Failing over costs the NEXT provider's latency on top of everything already
        spent. Past a point the honest move is to answer badly rather than keep the
        person waiting for an answer that might be good."""
        return self.remaining_s(reserve=True) >= need_s


@contextmanager
def budget(seconds: float, *, reserve_s: float = 1.5):
    """Open a budget for one turn. Nested budgets keep the tighter deadline: an inner
    scope may promise to be quicker, never slower than the turn it sits inside."""
    outer = _current.get()
    dl = Deadline(seconds, reserve_s=reserve_s)
    if outer is not None and outer.remaining_s() < seconds:
        dl = Deadline(outer.remaining_s(), reserve_s=reserve_s)
    token = _current.set(dl)
    try:
        yield dl
    finally:
        _current.reset(token)


def current() -> Deadline | None:
    """The budget in force, or None. None means unbudgeted, and unbudgeted is a real
    and supported mode - batch scripts, evals and the spec search have no one waiting
    and should not be cut off mid-thought to save a second nobody is counting."""
    return _current.get()


_ENDS = (". ", "! ", "? ", ".\n", "\n\n")


def clip_to_sentence(text: str, *, keep_min: int = 12) -> str:
    """Cut a truncated stream back to its last complete sentence.

    Half a sentence read aloud sounds like a crash; a shorter whole one just sounds
    brief. Below keep_min there is no sentence to fall back to, so the fragment is
    kept - saying something imperfect beats saying nothing.
    """
    t = (text or "").strip()
    if not t:
        return t
    best = max((t.rfind(e) for e in _ENDS), default=-1)
    if best < 0:
        return t
    kept = t[: best + 1].strip()
    # Measure what SURVIVES, not where the cut lands. Comparing the index instead
    # discarded "I checked the calendar." for being 23 characters into the string,
    # which is a whole usable sentence thrown away on an off-by-one.
    return kept if len(kept) >= keep_min else t
