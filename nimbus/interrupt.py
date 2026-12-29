"""Talking over Nimbus: is that a person, or Nimbus hearing itself?

The microphone used to be switched off while it spoke, because laptop speakers feed its own
voice straight back in. So a long answer could not be stopped. This works the other way round:

  1. While speaking, notice when the room gets louder than our own voice explains.
  2. Go silent at once. Now the microphone hears only the person, so no echo canceller has
     to be right.
  3. Listen to what they say. Real words end the reply. A cough, a "mm-hm" or our own echo
     does not, and the reply carries on from where it paused.

A wrong guess in step 1 costs a short pause, never an answer.
"""

from __future__ import annotations

import re
from collections import deque

import numpy as np

from .listen import worth_answering
from .tools.safety import CONFIRM_PHRASE
from .wake import detect

MIN_LEVEL = 0.012        # quieter than this at the microphone is nobody talking to us
FRAME_S = 0.03
SCORE = 0.4              # how much of a frame our own voice must fail to explain
RUN, OF = 6, 10          # 180 ms of that within 300 ms
LEARN = 40               # 1.2 s of our own voice before trusting what we learned from it
SURE = 80                # 2.4 s before judging at all: every false alarm came sooner
KEEP = 400               # 12 s of it
MAX_LAG = 34             # a second: Windows can take a third of one to play a sound
GIVE_UP = 3              # false alarms in one reply before it stops trying
EDGES = np.geomspace(150, 7000, 15)      # 14 bands, about as wide as the ear's

# Things people say to show they are listening. Not one of them means "stop".
_LISTENING = set("yeah yes yep yup ok okay right sure mm mmm hmm hm mhm uh um huh ah oh wow "
                 "nice cool great thanks thank you i see got it aha".split())
_HUSH = {"stop", "stop it", "stop talking", "stop there", "ok stop", "okay stop", "please stop",
         "quiet", "be quiet", "shush", "shut up", "enough", "that's enough", "thats enough",
         "never mind", "nevermind", "wait", "hold on", "hang on", "pause", "one second"}


def level(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def bands(x: np.ndarray, sr: int) -> np.ndarray:
    """How loud one frame is in each band of pitch."""
    if len(x) < 64:
        return np.zeros(len(EDGES) - 1)
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2 / len(x) ** 2
    at = np.searchsorted(np.fft.rfftfreq(len(x), 1 / sr), EDGES)
    return np.sqrt(np.add.reduceat(power, at[:-1]) + 1e-14)


class EchoGuard:
    """Notices sound in the microphone that our own voice does not explain.

    Loudness alone is a poor test: a person twice as loud as the echo was noticed 2 times
    in 18. But we know exactly what we are playing. So this learns how late, and how loudly
    at each pitch, the microphone hears it, and looks for sound at pitches we are not using.
    What it learns is kept from one reply to the next: the speakers and room do not change.
    """

    def __init__(self) -> None:
        self.pairs: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=KEEP)
        self.lag: int | None = None
        self.gain = self.noise = None
        self.new_reply()

    def new_reply(self) -> None:
        self.ours: list[np.ndarray] = []
        self.mic: list[np.ndarray] = []
        self.recent: deque[bool] = deque(maxlen=OF)
        self.false_alarms = 0

    def played(self, block: np.ndarray, sr: int) -> None:
        self.ours.append(bands(block, sr))

    def _explained(self, i: int) -> np.ndarray:
        """Our loudest in each band around when frame i was heard. The room blurs time."""
        lag = self.lag if self.lag is not None else 0
        near = self.ours[max(0, i - lag - 4):max(0, i - lag + 2)]
        return np.max(near, axis=0) if near else np.zeros(len(EDGES) - 1)

    def _learn(self) -> None:
        n = min(len(self.mic), len(self.ours) + MAX_LAG)
        if n >= LEARN:
            lo = max(0, n - 130)
            ours = np.array([o.sum() for o in self.ours])
            mic = np.array([m.sum() for m in self.mic[:n]])
            best, found = 0.0, None
            for lag in range(MAX_LAG):
                a, b = max(lo, lag), min(n, len(ours) + lag)
                if b - a < LEARN:
                    continue
                x, y = ours[a - lag:b - lag], mic[a:b]
                if x.std() > 0 and y.std() > 0 and (c := np.corrcoef(x, y)[0, 1]) > best:
                    best, found = c, lag
            if found is not None and best > 0.5:
                if found != self.lag:           # what was learned at another delay is wrong
                    self.pairs.clear()
                    self.pairs.extend((self.mic[i], None) for i in range(lo, n - 1))
                self.lag = found
        for k, (m, e) in enumerate(self.pairs):
            if e is None:
                i = max(0, n - 130) + k
                self.pairs[k] = (m, self._explained(i))
        if self.lag is not None and len(self.pairs) >= SURE:
            m = np.array([p[0] for p in self.pairs])
            e = np.array([p[1] for p in self.pairs])
            self.noise = np.percentile(m, 10, axis=0)
            on = np.where(e > e.max(axis=0) * 0.05, m / (e + 1e-9), np.nan)
            with np.errstate(all="ignore"):
                self.gain = np.nan_to_num(np.nanpercentile(on, 80, axis=0))

    def score(self, frame: np.ndarray, sr: int) -> float:
        """0 when our own voice explains this frame; about 1 when much of it is not us."""
        i = len(self.mic)
        now = bands(frame, sr)
        self.mic.append(now)
        ours = self._explained(i)
        self.pairs.append((now, ours))
        if i % 10 == 9:
            self._learn()
        if self.gain is None:
            return 0.0
        extra = np.log2((now + 1e-9) / (self.gain * ours * 1.3 + self.noise * 2 + 1e-9))
        return float(np.clip(extra, 0, 3).mean())

    def heard(self, frame: np.ndarray, sr: int, voiced: bool) -> bool:
        """One microphone frame. True when somebody seems to be talking over us."""
        s = self.score(frame, sr)
        self.recent.append(voiced and s > SCORE and level(frame) > MIN_LEVEL)
        if self.false_alarms >= GIVE_UP or sum(self.recent) < RUN:
            return False
        self.recent.clear()
        return True

    def false_alarm(self) -> None:
        """Carry on, lining the two sounds up afresh: playback stopped and started."""
        self.false_alarms += 1
        self.ours, self.mic = [], []


def _words(text: str) -> list[str]:
    return [w for w in (re.sub(r"^\W+|\W+$", "", t).lower() for t in text.split()) if w]


def _inside(part: list[str], whole: list[str]) -> bool:
    return any(whole[i:i + len(part)] == part for i in range(len(whole) - len(part) + 1))


def meant(heard: str | None, saying: str) -> str | None:
    """What the person said over us, or None if it was not really an interruption.

    `saying` is the reply being spoken, so our own echo can be told from their words.
    """
    raw = [t for t in (heard or "").split() if _words(t)]
    words, ours = _words(" ".join(raw)), _words(saying)
    # Nimbus asks for this word out loud. If an echo of the question could answer it, it
    # would approve its own actions. Said over the question, it has to be said again.
    if CONFIRM_PHRASE in words:
        return None
    for n in range(len(words), 0, -1):
        if (n > 1 or n == len(words)) and _inside(words[:n], ours):
            raw, words = raw[n:], words[n:]
            break
    parts = " ".join(words).replace("-", " ").split()
    nods = [w for w in parts if w in _LISTENING or re.fullmatch(r"[mhu.]+", w)]   # "M.M.H.M."
    if len(nods) == len(parts) or nods and all(w in nods or w in ours for w in parts):
        return None                         # a nod, or a nod among scraps of our own words
    for n in range(1, len(words)):          # "Lisbon. Stop." is a scrap of us, then them
        if all(w in ours for w in words[:n]) and is_hush(" ".join(raw[n:])):
            return " ".join(raw[n:])
    text = " ".join(raw)
    if len(words) == 1 and not (is_hush(text) or worth_answering(text) or detect(text).woke):
        return None
    return text


def is_hush(text: str) -> bool:
    """Just "stop": be quiet, there is nothing to answer."""
    w = detect(text)
    return " ".join(_words(w.remainder if w.woke else text)) in _HUSH
