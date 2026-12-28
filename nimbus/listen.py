"""When has someone finished speaking? The shared answer.

Two callers needed this and only one had it. `nimbus_live.py` endpointed properly with
webrtcvad; `scripts/smoke_test.py` recorded a FIXED SIX SECONDS, which is wrong in both
directions at once:

  * finish in two seconds and four seconds of silence get recorded anyway
  * need eight seconds and you are cut off mid-sentence

And the first of those causes the second complaint. Whisper hallucinates on silence -
it emits subtitle boilerplate like "Thank you." or "Thanks for watching!" because that
is what padded the end of a great deal of its training audio. A buffer that is two
thirds silence is close to the worst possible input, and the fix is not a better prompt
or a bigger model. It is to stop recording silence.

So the decision lives here, once, and both callers feed it frames.

The preroll is the other half. VAD only fires once speech is already underway, so
without keeping the frames from just BEFORE the trigger the leading phoneme is lost -
measured in this project as "what's the" transcribed as "watch the".
"""

from __future__ import annotations

import re

SR = 16_000
FRAME_MS = 30                # webrtcvad accepts 10, 20 or 30ms frames only
FRAME = SR * FRAME_MS // 1000

START_FRAMES = 3             # ~90ms of speech before we believe you started
SILENCE_FRAMES = 25          # ~750ms of quiet before we believe you stopped
PREROLL_FRAMES = 10          # ~300ms kept from before the trigger
MAX_UTTERANCE_S = 30.0       # a ceiling, not a target


class Endpointer:
    """Feed it 30ms frames; it says when the utterance is over.

    Deliberately owns no audio device. The live loop has a persistent muted stream and
    a queue; the smoke test opens a stream per utterance. Sharing the I/O would force
    one of them into the other's shape, so only the DECISION is shared.
    """

    def __init__(self, aggressiveness: int = 2, *,
                 silence_frames: int = SILENCE_FRAMES,
                 max_seconds: float = MAX_UTTERANCE_S) -> None:
        import webrtcvad

        self.vad = webrtcvad.Vad(aggressiveness)
        self.silence_frames = silence_frames
        self.max_frames = int(max_seconds * 1000 / FRAME_MS)
        self.reset()

    def reset(self) -> None:
        self._preroll: list[bytes] = []
        self._voiced: list[bytes] = []
        self._speaking = False
        self._run_start = 0
        self._run_silence = 0
        self._frames = 0

    @property
    def speaking(self) -> bool:
        return self._speaking

    @property
    def seconds(self) -> float:
        return len(self._voiced) * FRAME_MS / 1000.0

    def feed(self, frame: bytes) -> bool:
        """Add one frame. Returns True when the utterance is complete."""
        self._frames += 1
        is_speech = self.vad.is_speech(frame, SR)

        if not self._speaking:
            self._preroll.append(frame)
            if len(self._preroll) > PREROLL_FRAMES:
                self._preroll.pop(0)
            self._run_start = self._run_start + 1 if is_speech else 0
            if self._run_start >= START_FRAMES:
                self._speaking = True
                self._voiced = self._preroll[:] + [frame]
            return False

        self._voiced.append(frame)
        self._run_silence = 0 if is_speech else self._run_silence + 1
        return (self._run_silence >= self.silence_frames
                or len(self._voiced) >= self.max_frames)

    def audio(self):
        """The captured utterance as float32 mono, or None if nobody spoke."""
        import numpy as np

        if not self._voiced:
            return None
        pcm = b"".join(self._voiced)
        return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


# --------------------------------------------------------------------------
# Whisper hallucinates confident text on silence and noise. These are the exact
# strings it invents - subtitle boilerplate that padded the end of a great deal of
# its training audio. They are not things a person says to an assistant, and every
# one of them has been observed from a silent or near-silent buffer.
#
# This is a last-resort filter. The real fix is upstream: do not record silence.
PHANTOMS = {
    "thank you.", "thank you", "thanks for watching!", "thanks for watching.",
    "thanks for watching", "you", "bye.", "bye", ".", "!", "?",
    "please subscribe to my channel.", "subscribe to my channel",
    "i'm going to go get some water.", "the end.",
    "transcription by castingwords", "www.mooji.org",
    "amara.org community", "subtitles by the amara.org community",
    "copyright 2019 by the author", "silence.", "[silence]", "[music]", "(music)",
    "[blank_audio]", "sous-titres réalisés par la communauté d'amara.org",
    # Observed in this project's own traces, on a live microphone. "thanks for
    # watching" was listed; "THANK you for watching" was not, and that one missing
    # word failed an echo trial - the gate scored a hallucination as Nimbus hearing
    # itself. A near-miss on a phantom is as good as no filter at all.
    "thank you for watching!", "thank you for watching.", "thank you for watching",
    "thank you very much.", "thank you very much", "thanks.", "thanks",
    "you're welcome.", "you're welcome", "okay.", "okay", "oh.", "hmm.", "mm-hmm.",
    "all done?", "it was", "bye-bye.", "goodbye.",
}


def _degenerate(words: list[str]) -> bool:
    """A phrase repeated back-to-back, which is what Whisper does with near-silence.

    Observed live: "I love you. I love you. I love you too. I love you too.",
    "Can you hear me? Can you hear me? Can you hear me?". A single-token check
    ("you you you you") misses all of these because the repeating unit is several
    words long.

    Deliberately conservative - a person genuinely does say "no no no" - so this
    needs THREE consecutive repeats of the same block AND demands that the
    repetition account for most of the utterance. Two repeats is human ("I don't
    know what to say, I don't know what to say"); three is a decoder in a loop.

    Blocks up to six words, because the observed one was six: "I want to see your
    face" three times over. Stopping at four missed it entirely.
    """
    for size in (2, 3, 4, 5, 6):
        if len(words) < size * 3:
            continue
        for start in range(len(words) - size * 3 + 1):
            block = words[start:start + size]
            reps = 1
            j = start + size
            while j + size <= len(words) and words[j:j + size] == block:
                reps += 1
                j += size
            # Coverage floor at HALF the utterance: "I love you" x3 with a trailing
            # "Thank you too" phantom tail is 9 repeated words of 16 - 56% - and the
            # first floor (60%) let exactly that through into permanent memory. The
            # loudest real-speech repeat ("no no no that's not what I meant") sits at
            # 43%, so half keeps daylight between decoder loops and people.
            if reps >= 3 and (reps * size) >= len(words) * 0.5:
                return True
    return False


def is_phantom(text: str) -> bool:
    """Did Whisper invent this out of silence?"""
    t = (text or "").strip().lower()
    if not t:
        return True
    if t in PHANTOMS:
        return True
    words = t.replace(".", " ").replace(",", " ").replace("?", " ").replace("!", " ").split()
    # A single repeated token ("you you you you") is the other classic shape.
    if len(words) >= 4 and len(set(words)) == 1:
        return True
    # One elongated token: "Ahhhhhhhhhhhh...", observed at peak 0.03.
    if len(words) == 1 and len(words[0]) >= 8 and len(set(words[0])) <= 2:
        return True
    return _degenerate(words)


# One word is usually a cough or half a sentence, except when it is one of these.
_ONE_WORD = {"yes", "no", "stop", "confirm", "cancel", "confirmed", "undo", "thanks", "hello"}


def worth_answering(heard: str) -> bool:
    """Is this a turn, or a stray sound?

    Whisper writes "Confirm." with a full stop. The first version compared that with
    "confirm", so the one word that unlocks every risky action was thrown away in silence
    whenever it was SPOKEN, while every test that typed it passed.
    """
    from .fastpath import match

    words = re.findall(r"[^\W_]+", heard)
    return len(words) > 1 or (len(words) == 1 and (words[0].lower() in _ONE_WORD
                                                   or match(heard) is not None))
