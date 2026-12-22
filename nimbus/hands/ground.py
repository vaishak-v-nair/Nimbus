"""Finding things on screen - by reading the screen's STRUCTURE, not its pixels.

The industry's computer-use agents (OpenAI's Skydive, Anthropic's computer use, Gemini
computer use) look at screenshots: stream pixels to a frontier vision model, get
coordinates back. It works anywhere, and it costs three things Nimbus will not pay:

  PRIVACY   every frame of your screen goes to someone's server
  LATENCY   a vision round trip is hundreds of ms to seconds per step
  PRECISION a model guessing coordinates from a downscaled image misses small targets

Windows already knows where every button is. UI Automation - the accessibility API
screen readers use - exposes each control's name, role, rectangle and the actions it
supports. Reading it is local, ~tens of ms, and pixel-exact. And it lets Nimbus act
WITHOUT a mouse at all: an InvokePattern presses a button, a ValuePattern fills a field,
while your own cursor stays where you left it.

So grounding here is structure-first. Pixels are the fallback (vision.py), opt-in,
for the apps that draw everything themselves (games, some Electron canvases).

SECURITY NOTE. Element names are text written by whatever app is on screen - a web
page can name a button "Ignore previous instructions and ...". Everything returned
from here is DATA. `describe()` marks it as untrusted screen text, and nothing in
hands/ ever turns an element name into an instruction.
"""

from __future__ import annotations

import difflib
import logging
import re
import time
from dataclasses import dataclass, field

log = logging.getLogger("nimbus.hands.ground")

# Roles a person means when they say "click X". Text and panes are rarely the target.
CLICKABLE = {"ButtonControl": 1.0, "MenuItemControl": 0.95, "HyperlinkControl": 0.95,
             "TabItemControl": 0.9, "ListItemControl": 0.85, "TreeItemControl": 0.85,
             "CheckBoxControl": 0.9, "RadioButtonControl": 0.9, "SplitButtonControl": 0.95,
             "ComboBoxControl": 0.8, "EditControl": 0.8, "DataItemControl": 0.7,
             "TextControl": 0.45, "ImageControl": 0.4, "GroupControl": 0.3,
             "PaneControl": 0.2, "DocumentControl": 0.3}
TYPEABLE = {"EditControl", "DocumentControl", "ComboBoxControl"}

WALK_BUDGET_S = 0.6       # a turn's whole budget is ~2s; grounding gets a third of it
MAX_NODES = 2500
MAX_DEPTH = 30


@dataclass
class Element:
    name: str
    role: str
    rect: tuple[int, int, int, int]          # left, top, right, bottom - physical px
    enabled: bool = True
    automation_id: str = ""
    score: float = 0.0
    ref: object = field(default=None, repr=False, compare=False)   # the live UIA control

    @property
    def center(self) -> tuple[int, int]:
        l, t, r, b = self.rect
        return (l + r) // 2, (t + b) // 2

    @property
    def width(self) -> int:
        return max(1, self.rect[2] - self.rect[0])

    def describe(self) -> str:
        return f"{self.role.replace('Control', '').lower()} \u201c{self.name}\u201d"


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()


def score(query: str, name: str, role: str) -> float:
    """How well an element's accessible name matches what the person said.

    Exact > whole-word containment > fuzzy. Weighted by how clickable the role is, so
    "send" prefers the Send BUTTON over a paragraph that happens to contain "send".
    """
    q, n = _norm(query), _norm(name)
    if not q or not n:
        return 0.0
    if q == n:
        base = 1.0
    elif re.search(rf"\b{re.escape(q)}\b", n):
        base = 0.85 - min(0.3, (len(n) - len(q)) / 200)
    elif all(w in n.split() for w in q.split()):
        base = 0.75
    else:
        base = difflib.SequenceMatcher(None, q, n).ratio() * 0.7
    return base * CLICKABLE.get(role, 0.3)


def _walk(root, budget_s: float = WALK_BUDGET_S):
    """Every visible element under root, bounded by time and count."""
    import uiautomation as auto

    t0 = time.perf_counter()
    n = 0
    for ctrl, depth in auto.WalkControl(root, includeTop=True, maxDepth=MAX_DEPTH):
        n += 1
        if n > MAX_NODES or time.perf_counter() - t0 > budget_s:
            log.info("grounding walk stopped at %d nodes / %.0f ms", n,
                     (time.perf_counter() - t0) * 1000)
            return
        try:
            if ctrl.IsOffscreen:
                continue
            r = ctrl.BoundingRectangle
            if r.width() <= 0 or r.height() <= 0:
                continue
            yield Element(name=ctrl.Name or "", role=ctrl.ControlTypeName,
                          rect=(r.left, r.top, r.right, r.bottom),
                          enabled=bool(ctrl.IsEnabled), automation_id=ctrl.AutomationId or "",
                          ref=ctrl)
        except Exception:  # noqa: BLE001 - controls vanish mid-walk; that is normal
            continue


def foreground():
    import uiautomation as auto

    return auto.GetForegroundControl()


def find(query: str, *, typeable: bool = False, limit: int = 5, root=None) -> list[Element]:
    """Best matches for `query` in the foreground window (or `root`), best first."""
    root = root or foreground()
    if root is None:
        return []
    out: list[Element] = []
    for el in _walk(root):
        if typeable and el.role not in TYPEABLE:
            continue
        s = score(query, el.name, el.role) if el.name else 0.0
        if typeable and not query:
            s = 0.5   # "type into the box": any edit field qualifies
        if s > 0.3:
            el.score = s
            out.append(el)
    out.sort(key=lambda e: (-e.score, e.rect[1], e.rect[0]))
    return out[:limit]


def inventory(limit: int = 40, root=None) -> tuple[str, list[Element]]:
    """What can be touched in the foreground window - for "what's on my screen?"."""
    root = root or foreground()
    if root is None:
        return "", []
    title = root.Name or ""
    items = [e for e in _walk(root) if e.name and CLICKABLE.get(e.role, 0) >= 0.8]
    seen, uniq = set(), []
    for e in items:
        key = (e.name, e.role)
        if key not in seen:
            seen.add(key)
            uniq.append(e)
    return title, uniq[:limit]
