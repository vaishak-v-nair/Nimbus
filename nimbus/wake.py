"""\"Hey Nimbus\" — the wake word. M4.

The product is named for a phrase that did not work. Nimbus has been push-to-talk
since M0, which means it has never once been what it says on the box.

WHY NOT openWakeWord. It is the obvious choice and it ships pretrained models for
alexa, hey_jarvis and hey_mycroft - but not for Nimbus, and a custom model needs a
synthetic-sample generation pipeline plus training. That is a real project, and it
would buy a capability we can already have for nothing.

WHAT THIS DOES INSTEAD. The pieces are already in memory: VAD says when someone spoke,
and Whisper is loaded anyway. So a speech burst gets transcribed and the text is
checked for the phrase. Costs one short STT call while idle, needs no new model, no
training data, and no second wake engine to keep in sync - and it works for ANY wake
phrase, including whatever this gets renamed to.

THE HARD PART IS NOT MATCHING, IT IS MISHEARING. Whisper does not return "hey nimbus"
reliably. Across real takes it produces "hey nimbus", "Hey, Nimbus.", "hey nimbes",
"hey limbus", "a nimbus", "hey nimbo". A literal comparison fails on most of those,
so the match is fuzzy over the NAME while the greeting stays loose - and the whole
utterance is returned, so "Hey Nimbus, what's the weather" wakes AND asks in one
breath, the way a person actually talks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

WAKE_NAME = "nimbus"

# Greetings that may precede the name. "nimbus" alone also wakes it - if you say the
# assistant's name, you are talking to the assistant.
_GREETINGS = ("hey", "hi", "hello", "ok", "okay", "yo", "hay", "a", "hey there",
              # A multilingual ear (NIMBUS_LANG) writes the same sounds in Indian
              # scripts: Devanagari, Malayalam, Tamil.
              "हे", "है", "हाय", "ഹേ", "ഹായ്", "ஹே", "ஹாய்")

# What Whisper actually returns for "nimbus" on real audio. Each of these was either
# observed or is one edit away from the name; the distance check below catches the rest.
_NEAR_MISSES = {
    "nimbus", "nimbuz", "nimbis", "nimbes", "nimbo", "nimbas", "nimbous",
    "limbus", "nymphus", "nimbush", "nimbers", "numbers", "nimbys", "nimb",
    # "Nimbus" as large-v3-turbo writes it when it is transcribing Hindi, Malayalam or
    # Tamil. Distance matching is meaningless across scripts, so these are listed.
    "निंबस", "निम्बस", "निम्बस", "निमबस", "നിംബസ്", "നിമ്പസ്", "நிம்பஸ்", "நிம்பஸ",
}

# Distance 1 is too tight (misses "nimbes"); 3 is too loose ("minus", "number" would
# pass). 2 was chosen to accept every observed mishearing and reject common words.
MAX_NAME_DISTANCE = 2

# Punctuation and symbols only. The old `[^\w\s]` also deleted Indic vowel signs and
# viramas (Unicode Mn/Mc are not \w), turning "निंबस" into "नबस" so it could never wake.
_PUNCT = re.compile(r"[^\w\s\u0900-\u0DFF]")


def _distance(a: str, b: str, cap: int = 3) -> int:
    """Levenshtein, bailing out early. Only small distances matter here."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def _is_name(word: str) -> bool:
    w = word.strip().lower()
    if w in _NEAR_MISSES:
        return True
    # Guard the length: short words are close to everything, and "minus" or "nice"
    # waking the assistant mid-conversation is worse than missing one "hey Nimbus".
    return len(w) >= 5 and _distance(w, WAKE_NAME, MAX_NAME_DISTANCE) <= MAX_NAME_DISTANCE


@dataclass(frozen=True)
class Wake:
    woke: bool
    remainder: str = ""     # what was said AFTER the wake phrase, if anything
    matched: str = ""       # the word that was taken to be the name


# ---------------------------------------------------------------------------
# Spoken lifecycle: "go to sleep" / "wake up".
#
# Asked live - "Nimbus, go to sleep", "turn off yourself" - the assistant answered
# "I can't do that", which was true and absurd in the same breath: the one machine
# actually holding the microphone had no verb for its own attention.
#
# THE COSTS ARE ASYMMETRIC, so the matching is too. A false SLEEP is a minor
# annoyance recoverable with one wake phrase; a false WAKE is an eavesdropper. So
# wake stays strict (fuzzy on the name only, sentence-initial), while sleep accepts
# one unrecognised leading token - because Whisper renders "Nimbus, go to sleep" as
# "Members, go to sleep", and refusing to sleep over a mangled vocative serves nobody.

# Bare phrases: complete utterances, not substrings. "turn off the music" must route
# to media control, so the utterance has to BE the phrase once the name is stripped.
_SLEEP_BARE = {
    "go to sleep", "goto sleep", "go sleep", "turn off", "turn off yourself",
    "turn yourself off", "switch off", "shut down", "power down", "go to bed",
    "good night", "goodnight", "sleep now", "sleep",
}
# Farewells sleep it ONLY when addressed by name. A bare "bye" near an open mic is
# usually for the person leaving the room, not for the assistant.
_SLEEP_NAMED = {"bye", "goodbye", "bye bye", "see you", "good night", "goodnight"}

_WAKE_BARE = {"wake up", "wake", "wakey wakey", "are you there", "you there"}

# "don't go to sleep" is the opposite instruction wearing the same tail.
_NEGATIONS = {"dont", "don", "not", "never", "no", "stop"}


def _strip_address(words: list[str]) -> tuple[list[str], bool]:
    """Remove greeting/name tokens from either end; report whether the name appeared."""
    named = False
    while words and (words[0].lower() in _GREETINGS or _is_name(words[0])):
        named = named or _is_name(words[0])
        words = words[1:]
    while words and _is_name(words[-1]):
        named = True
        words = words[:-1]
    return words, named


def command(text: str) -> str | None:
    """Lifecycle verdict for one utterance: 'sleep', 'wake', or None (not lifecycle).

    Deterministic and code-level, like confirmations: whether the assistant is
    listening must never depend on a model's mood, and the phrase that stops it
    must work on the day everything else is broken.
    """
    if not text:
        return None
    words = _PUNCT.sub(" ", text).lower().split()
    if any(w in _NEGATIONS for w in words):
        return None
    rest, named = _strip_address(list(words))
    phrase = " ".join(rest)

    if phrase in _WAKE_BARE:
        return "wake"
    if phrase in _SLEEP_BARE or (named and phrase in _SLEEP_NAMED):
        return "sleep"
    # One unrecognised leading token, then a sleep phrase: the mangled-vocative case
    # ("Members, go to sleep"). Sleep only - wake never gets this latitude.
    if len(rest) > 1:
        tail = " ".join(rest[1:])
        if tail in _SLEEP_BARE:
            return "sleep"
    return None


def detect(text: str, *, require_greeting: bool = False) -> Wake:
    """Was the assistant addressed, and what else was said in the same breath?

    require_greeting=True demands "hey nimbus" rather than a bare "nimbus". Useful in
    a noisy room, at the cost of the natural case where someone just says the name.
    """
    if not text:
        return Wake(False)
    words = _PUNCT.sub(" ", text).split()
    if not words:
        return Wake(False)

    # Only look near the START. The wake word is how a sentence begins; finding
    # "nimbus" in the middle of a long sentence means it was being talked ABOUT.
    for i, w in enumerate(words[:3]):
        if not _is_name(w):
            continue
        if require_greeting:
            if i == 0 or words[i - 1].strip(",.").lower() not in _GREETINGS:
                continue
        return Wake(True, " ".join(words[i + 1:]).strip(), w)
    return Wake(False)
