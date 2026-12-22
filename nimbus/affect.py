"""Vocal affect — P9/S1. Nimbus hears HOW something was said, not just what.

emotion2vec+ Large: MIT licence, ~300M parameters, nine classes, multilingual, and
already smaller than the Whisper model this project loads for every utterance. It reads
audio Nimbus has captured anyway.

TWO RULES DECIDE THE WHOLE DESIGN.

1. IT CHANGES BEHAVIOUR, IT NEVER MAKES AN ANNOUNCEMENT.

   Nimbus does not say "you sound stressed". It shortens the answer, drops the persona
   flourish, and stops volunteering three reminders. Same signal, spent well.

   Three reasons, in increasing order of how much they cost to learn the hard way:
   the classifier is often wrong, and a machine confidently naming your inner state and
   missing is worse than silence; a claim about a person's emotional state is the exact
   thing the EU AI Act restricts, while adjusting one's own speaking style is not; and
   a person who reads the room does not announce that they read the room.

2. IT NEVER DELAYS A TURN.

   Measured on this machine, CPU: 291-394 ms per utterance. That is a quarter of the
   entire latency budget, and this project has already shipped one bug where a model
   sat on the critical path and nobody noticed until a turn took 17 seconds. So the
   read happens in a BACKGROUND THREAD started the moment audio exists, and the reply
   collects whatever is ready. Not ready means no reading, and no reading means Nimbus
   behaves exactly as it does today.

Class L: the audio and the reading never leave the machine and never enter a hosted
prompt. What reaches the model is at most a short instruction about delivery - never
the label, never a score, never the recording.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass

log = logging.getLogger("nimbus.affect")

MODEL_ID = "iic/emotion2vec_plus_large"

# Below this the reading is discarded. emotion2vec returns a distribution, and a top
# class at 0.4 among nine options is a shrug, not a signal. Acting on a shrug is how a
# feature becomes a random number generator with opinions.
MIN_CONFIDENCE = 0.60

# The nine classes collapse to three BEHAVIOURS, because that is all Nimbus can
# usefully do differently. Distinguishing sad from fearful buys nothing when the
# response to both is "be brief and do not pile on".
#
# `neutral`, `other` and `unknown` deliberately map to nothing: the common case is that
# a person sounds like a person, and the correct behaviour then is today's behaviour.
BEHAVIOUR = {
    "angry": "terse",
    "disgusted": "terse",
    "sad": "gentle",
    "fearful": "gentle",
    "happy": "warm",
    "surprised": "warm",
}

# What the model is told. Instructions about DELIVERY only - none of these name an
# emotion, state a diagnosis, or tell the model something about the person. A model
# that is told "the user is angry" will eventually say "I can tell you're angry".
DIRECTION = {
    "terse": ("Answer in as few words as are still useful. No pleasantries, no "
              "suggestions, no follow-up questions. Do not comment on their tone."),
    "gentle": ("Keep it short and plain. Do not be cheerful, do not add suggestions, "
               "and do not offer sympathy or comment on how they sound."),
    "warm": ("A little warmth is welcome. Stay brief. Do not comment on their tone."),
}


@dataclass(frozen=True)
class Reading:
    label: str
    score: float
    behaviour: str
    ms: float

    @property
    def direction(self) -> str:
        return DIRECTION.get(self.behaviour, "")


class Affect:
    """Loads emotion2vec once, reads in the background, degrades to nothing."""

    def __init__(self, *, model_id: str = MODEL_ID) -> None:
        self.model_id = model_id
        self._model = None
        self._load_failed = False
        self._lock = threading.Lock()
        self._pending: dict[str, Reading | None] = {}

    # ---------- availability ----------

    @staticmethod
    def enabled() -> bool:
        """OFF unless asked for. A sense that reads a person's voice is not a default."""
        return os.environ.get("NIMBUS_AFFECT") == "1"

    def _ensure_model(self) -> bool:
        """Load once, on first use, and remember failure so we do not retry every turn."""
        if self._model is not None:
            return True
        if self._load_failed:
            return False
        with self._lock:
            if self._model is not None:
                return True
            try:
                from funasr import AutoModel
            except Exception as e:  # noqa: BLE001
                log.warning("affect unavailable (%s). install with: "
                            'uv pip install -e ".[affect]"', e)
                self._load_failed = True
                return False
            try:
                t0 = time.perf_counter()
                self._model = AutoModel(model=self.model_id, disable_update=True)
                log.info("emotion2vec loaded in %.0fms", (time.perf_counter() - t0) * 1000)
            except Exception as e:  # noqa: BLE001
                log.warning("could not load %s: %s", self.model_id, e)
                self._load_failed = True
                return False
        return True

    # ---------- reading ----------

    def read(self, wav_path: str) -> Reading | None:
        """Synchronous read. Prefer `start`/`collect` — this one costs ~300ms inline."""
        if not self._ensure_model():
            return None
        try:
            t0 = time.perf_counter()
            res = self._model.generate(wav_path, granularity="utterance",
                                       extract_embedding=False)
            ms = (time.perf_counter() - t0) * 1000
        except Exception as e:  # noqa: BLE001
            log.warning("affect read failed: %s", e)
            return None
        if not res:
            return None

        r = res[0]
        pairs = list(zip(r.get("labels", []), r.get("scores", [])))
        if not pairs:
            return None
        label, score = max(pairs, key=lambda p: p[1])
        # Labels arrive as "生气/angry" in some builds; take the English side.
        label = label.split("/")[-1].strip().lower().strip("<>")
        if score < MIN_CONFIDENCE:
            log.debug("affect %s @ %.2f below floor %.2f — discarded",
                      label, score, MIN_CONFIDENCE)
            return None
        behaviour = BEHAVIOUR.get(label, "")
        if not behaviour:
            return None          # neutral / other / unknown: behave exactly as normal
        return Reading(label, float(score), behaviour, ms)

    # ---------- the asynchronous path, which is the one to use ----------

    def start(self, key: str, wav_path: str) -> None:
        """Begin reading in the background. Returns immediately.

        Call this the moment the recording exists - in parallel with STT and the model
        call, never in front of them.
        """
        if not self.enabled():
            return
        self._pending[key] = None

        def _run() -> None:
            self._pending[key] = self.read(wav_path)

        threading.Thread(target=_run, daemon=True).start()

    def collect(self, key: str, *, wait_ms: float = 0.0) -> Reading | None:
        """Take whatever is ready. Waiting is opt-in and bounded.

        Default is zero wait: if the read has not finished by the time the reply is
        being composed, Nimbus proceeds without it. A missed reading costs a small
        adjustment. A delayed reply costs the conversation.
        """
        deadline = time.perf_counter() + wait_ms / 1000.0
        while self._pending.get(key) is None and time.perf_counter() < deadline:
            time.sleep(0.01)
        return self._pending.pop(key, None)
