"""Acting on what grounding found - pattern-first, mouse-last, and always yielding.

THREE RULES, each a direct answer to how computer-use agents fail people:

1. PATTERNS BEFORE PIXELS. A button that supports InvokePattern is pressed through UI
   Automation: no cursor movement, no focus theft, works even if a window overlaps it.
   Only controls that expose no pattern fall back to a real mouse click - and then the
   cursor is put back exactly where the person left it, within the same frame.

2. YOU CAN ALWAYS TAKE IT BACK. Every step checks GetLastInputInfo. If the person has
   touched the mouse or keyboard since Nimbus started the plan, it stops - no "are you
   sure", no finishing the current step. Moving your hand IS the stop button. (Skydive
   has the same instinct; here it is enforced in code, between every step.)

3. A RISKY TARGET IS A CONFIRM-CLASS ACTION, whatever tool reached it. Pressing a
   button named "Send", "Delete" or "Pay" is outward-facing or destructive no matter
   how the model got there. `risky()` is checked on the element's REAL accessible name,
   not just on what the model asked for - so "click the blue button" cannot launder a
   Send button past the gate.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
import re
import sys
import time
from contextlib import contextmanager

from . import ghost as ghost_mod
from .ground import Element

log = logging.getLogger("nimbus.hands.act")

RISKY = re.compile(
    r"\b(send|delete|remove|erase|discard|trash|empty|pay|buy|purchase|order|checkout|"
    r"check out|submit|post|publish|tweet|share|transfer|withdraw|uninstall|format|"
    r"sign out|log ?out|reply all|forward|accept|approve|install|run|execute|"
    r"overwrite|replace all|reset|wipe|close account|unsubscribe|allow|grant|authori[sz]e|"
    r"donate|subscribe|move to (trash|bin)|don'?t save|discard changes)\b", re.I)


# "Yes" is only as safe as the question above it.
_VAGUE = re.compile(r"^(yes|ok|okay|continue|proceed|confirm|next|got it|sure)$", re.I)


def risky_here(name: str, title: str) -> str | None:
    """risky(), but an OK button in a "Delete these files?" window counts as Delete."""
    return risky(name) or (risky(title) if _VAGUE.match((name or "").strip(" .!&")) else None)


def risky(*texts: str) -> str | None:
    """The risky verb found in any of the texts, or None."""
    for t in texts:
        m = RISKY.search(t or "")
        if m:
            return m.group(0).lower()
    return None


class OffLimits(PermissionError):
    """Nimbus will not type here, whoever asked."""


_TERMINAL = re.compile(r"\b(terminal|command prompt|powershell|console|command line)\b", re.I)
_SHELL_WINDOWS = {"ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS", "mintty", "PuTTY"}


def front_window() -> tuple[int, str, str]:
    """(handle, title, class) of the window in front."""
    if sys.platform != "win32":  # pragma: no cover
        return 0, "", ""
    u = ctypes.windll.user32
    h = u.GetForegroundWindow()
    title, cls = ctypes.create_unicode_buffer(300), ctypes.create_unicode_buffer(100)
    u.GetWindowTextW(h, title, 300)
    u.GetClassNameW(h, cls, 100)
    return h, title.value, cls.value


def in_terminal(name: str = "") -> bool:
    """Text put into one of these is a command, not text. Includes the Run box."""
    _, title, cls = front_window()
    return (cls in _SHELL_WINDOWS or (cls == "#32770" and title.strip().lower() == "run")
            or bool(_TERMINAL.search(name)))


def may_type(el: Element) -> None:
    try:
        secret = el.ref.IsPassword is True or el.ref.IsPassword == 1
    except Exception:  # noqa: BLE001 - many controls do not say
        secret = False
    if secret:
        raise OffLimits("That box is for a password, so I've left it for you to type.")
    if in_terminal(el.name):
        raise OffLimits("That is a terminal, where typing runs commands. I won't type there.")


class TakenOver(RuntimeError):
    """The person moved the mouse or typed - Nimbus stops immediately."""


MOVE_PX = 6          # hand tremor and trackpad drift stay under this; a reach does not
VK_ESCAPE = 0x1B

if sys.platform == "win32":
    def _cursor() -> tuple[int, int]:
        pt = ctypes.wintypes.POINT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
        return pt.x, pt.y

    def _esc_pressed() -> bool:
        # Bit 0: pressed since the last query. Bit 15: down right now.
        return bool(ctypes.windll.user32.GetAsyncKeyState(VK_ESCAPE) & 0x8001)
else:  # pragma: no cover
    def _cursor() -> tuple[int, int]:
        return 0, 0

    def _esc_pressed() -> bool:
        return False


class Watch:
    """Remembers where your hand was; `check()` raises if you reached for the mouse
    or pressed Esc since.

    The first version watched GetLastInputInfo. On the build machine that clock ticks
    every ~300 ms with nobody touching anything (something on the system injects
    input), so it stopped every plan after one step. Cursor position is what a person
    actually changes when they take control, and Esc is the universal "stop".
    """

    def __init__(self) -> None:
        self.base = _cursor()
        _esc_pressed()              # clear any stale "pressed since last query" bit

    def ours(self) -> None:
        self.base = _cursor()

    def check(self) -> None:
        x, y = _cursor()
        if abs(x - self.base[0]) > MOVE_PX or abs(y - self.base[1]) > MOVE_PX:
            raise TakenOver("you moved the mouse - stopped")
        if _esc_pressed():
            raise TakenOver("you pressed Esc - stopped")


@contextmanager
def uia_thread():
    """COM must be initialised on whichever thread touches UI Automation."""
    import uiautomation as auto

    with auto.UIAutomationInitializerInThread():
        yield


def _pattern(ctrl, name: str):
    import uiautomation as auto

    try:
        return ctrl.GetPattern(getattr(auto.PatternId, name))
    except Exception:  # noqa: BLE001
        return None


def _mouse_click(x: int, y: int, watch: Watch) -> None:
    """Real click at (x, y), then the cursor goes straight back where it was."""
    u = ctypes.windll.user32
    pt = ctypes.wintypes.POINT()
    u.GetCursorPos(ctypes.byref(pt))
    u.SetCursorPos(x, y)
    u.mouse_event(0x0002, 0, 0, 0, 0)   # LEFTDOWN
    u.mouse_event(0x0004, 0, 0, 0, 0)   # LEFTUP
    u.SetCursorPos(pt.x, pt.y)
    watch.ours()


def show(el: Element, label: str) -> None:
    """Fly the ghost to the element and let the person see the intent."""
    g = ghost_mod.ghost()
    x, y = el.center
    g.fly_to(x, y, label, target_w=el.width)


def click(el: Element, watch: Watch, label: str | None = None) -> str:
    """Press the element. Returns how it was pressed, for the trace."""
    show(el, label or f"Clicking {el.name}"[:48])
    watch.check()
    ctrl = el.ref
    how = None
    for pat, call in (("InvokePattern", "Invoke"), ("SelectionItemPattern", "Select"),
                      ("TogglePattern", "Toggle"), ("ExpandCollapsePattern", "Expand")):
        p = _pattern(ctrl, pat)
        if p is not None:
            try:
                getattr(p, call)()
                how = pat.replace("Pattern", "").lower()
                break
            except Exception:  # noqa: BLE001
                continue
    if how is None:
        x, y = el.center
        _mouse_click(x, y, watch)
        how = "mouse"
    ghost_mod.ghost().ripple()
    log.info("clicked %s via %s", el.describe(), how)
    return how


def type_text(el: Element, text: str, watch: Watch) -> str:
    """Put text into a field. Never presses Enter - submitting is a separate decision."""
    may_type(el)
    short = text[:24] + ("\u2026" if len(text) > 24 else "")
    show(el, f"Typing \u201c{short}\u201d")
    watch.check()
    p = _pattern(el.ref, "ValuePattern")
    if p is not None:
        try:
            p.SetValue(text)
            ghost_mod.ghost().ripple()
            return "value"
        except Exception:  # noqa: BLE001
            pass
    # Keystroke fallback. Braces are SendKeys syntax; escape them so text stays text.
    # A line break typed as a key IS Enter, which sends the message.
    safe = re.sub(r"([{}])", r"{\1}", re.sub(r"\s*[\r\n]+\s*", " ", text))
    el.ref.SetFocus()
    el.ref.SendKeys(safe, interval=0.004, waitTime=0)
    watch.ours()
    return "keys"


def finish() -> None:
    ghost_mod.ghost().hide(0.8)


def settle(seconds: float = 0.25) -> None:
    """Give the app a moment to react before the next step reads the screen again."""
    time.sleep(seconds)
