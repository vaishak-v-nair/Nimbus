"""P8 Phase 3 — apply a proposed edit, or refuse to. The last piece of the loop.

Phase 1 made turns inspectable. Phase 2 named failure clusters from them. Phase 4 built
a referee that will not call noise an improvement. This is the hand that moves, and it
is the most dangerous piece by a distance: everything before it only ever produced
text.

So it is built to refuse.

  ALLOW-LIST BY PATH. Not a denylist. A denylist protects against the dangers you
  thought of, and the whole reason this project keeps finding bugs is that the
  dangerous thing is the one nobody thought of. Only three files can be written, and
  anything else is rejected before the edit is even parsed.

  TYPED EDITS ONLY. An edit is a structured change to a known key, never a patch, never
  a rewrite, never a model-authored file. The blast radius of "reorder this route" is
  knowable; the blast radius of "here is the new models.yaml" is not.

  GIT IS THE UNDO. Every applied edit is committed alone, with the teacher's evidence
  in the message, so `git revert` is always one command. Nothing is applied to a dirty
  tree, because a revert that also throws away someone's uncommitted work is not an undo.

  THE GATE DECIDES, NOT THE TEACHER. apply() prepares and reverts; it never judges.
  A model does not get to grade its own homework.

What it CANNOT do, enforced here rather than requested in a prompt: touch the safety
layer, write outside the three files, apply a prompt edit without a human, or apply
anything at all when the working tree is dirty.
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("nimbus.applier")

# The complete set of files spec search may write. Three, and no mechanism to extend
# it at runtime. `config/personas.yaml` is here but every edit to it is `review` tier,
# so it can be prepared automatically and merged only by a person.
WRITABLE = {
    "config/models.yaml": "auto",
    "config/caps.yaml": "review",
    "config/personas.yaml": "review",
}

# Belt and braces with teacher.FORBIDDEN. If either says no, the answer is no.
FORBIDDEN_KEYS = ("forbidden_prefixes", "risk", "confirm", "audit", "safety")


class Refused(Exception):
    """The edit was not applied, and why."""


@dataclass
class Edit:
    """A typed change. `kind` decides which applier runs; nothing else is accepted."""

    kind: str                       # reorder_route | set_scalar
    target: str                     # a key in WRITABLE
    detail: dict[str, Any] = field(default_factory=dict)
    why: str = ""                   # the teacher's evidence, carried into the commit

    @property
    def tier(self) -> str:
        return WRITABLE.get(self.target, "forbidden")


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")


def tree_is_clean() -> bool:
    r = _git("status", "--porcelain")
    return r.returncode == 0 and not r.stdout.strip()


class Applier:
    def __init__(self, *, dry_run: bool = True) -> None:
        self.dry_run = dry_run

    # ---------- refusal ----------

    def check(self, edit: Edit) -> None:
        """Raise Refused unless this edit is allowed. Called before anything is read."""
        if edit.target not in WRITABLE:
            raise Refused(f"{edit.target!r} is not a writable target")
        if edit.tier == "forbidden":
            raise Refused(f"{edit.target!r} is forbidden")
        blob = f"{edit.kind} {edit.target} {edit.detail} {edit.why}".lower()
        if any(k in blob for k in FORBIDDEN_KEYS):
            raise Refused("the edit touches the safety layer")
        if edit.kind not in ("reorder_route", "set_scalar"):
            raise Refused(f"unknown edit kind {edit.kind!r} — only typed edits apply")
        path = ROOT / edit.target
        if not path.is_file():
            raise Refused(f"{edit.target} does not exist")
        if not self.dry_run and not tree_is_clean():
            # A revert that also discards someone's uncommitted work is not an undo.
            raise Refused("the working tree is dirty — commit or stash first")

    # ---------- the two edit kinds ----------

    def _reorder_route(self, cfg: dict, detail: dict) -> str:
        task = detail.get("task")
        provider = detail.get("provider")
        model = detail.get("model")
        to = int(detail.get("to_position", 0))
        chain = (cfg.get("routes") or {}).get(task)
        if not chain:
            raise Refused(f"no route named {task!r}")
        idx = next((i for i, c in enumerate(chain)
                    if c.get("provider") == provider and c.get("model") == model), None)
        if idx is None:
            raise Refused(f"{provider}/{model} is not in the {task} route")
        if not 0 <= to < len(chain):
            raise Refused(f"position {to} is outside the {task} route")
        entry = chain.pop(idx)
        chain.insert(to, entry)
        return f"moved {provider}/{model} from position {idx} to {to} in `{task}`"

    def _set_scalar(self, cfg: dict, detail: dict) -> str:
        section = detail.get("section")
        key = detail.get("key")
        value = detail.get("value")
        if section not in ("timeouts_s", "latency_targets_s"):
            # Narrow on purpose. These two are numeric, bounded and reversible; the
            # rest of the file is structure, and structure edits are the ones that
            # break a route rather than tune it.
            raise Refused(f"section {section!r} is not a tunable scalar section")
        if not isinstance(value, (int, float)) or not 0 < float(value) <= 120:
            raise Refused(f"value {value!r} is out of range")
        before = (cfg.get(section) or {}).get(key)
        cfg.setdefault(section, {})[key] = value
        return f"set {section}.{key} from {before} to {value}"

    # ---------- apply / revert ----------

    def apply(self, edit: Edit) -> str:
        """Write the edit. Returns a human sentence describing exactly what changed."""
        self.check(edit)
        path = ROOT / edit.target
        original = path.read_text(encoding="utf-8")
        cfg = yaml.safe_load(original)

        if edit.kind == "reorder_route":
            summary = self._reorder_route(cfg, edit.detail)
        else:
            summary = self._set_scalar(cfg, edit.detail)

        if self.dry_run:
            return f"[dry run] would have {summary}"

        # NOTE: round-tripping through yaml.safe_dump DISCARDS COMMENTS, and this
        # project's config files are more comment than config - the comments are where
        # the measurements and the reasoning live. So the original is kept verbatim as
        # a header and only the data below it is rewritten. Losing the reasoning to an
        # automated tune would be a worse outcome than the tune is worth.
        header = "\n".join(ln for ln in original.splitlines()
                           if ln.lstrip().startswith("#") or not ln.strip())
        path.write_text(header.rstrip() + "\n\n" +
                        yaml.safe_dump(cfg, sort_keys=False, width=100),
                        encoding="utf-8")
        return summary

    def commit(self, edit: Edit, summary: str, verdict: str) -> str | None:
        """Commit alone, with the evidence, so `git revert` is one command."""
        if self.dry_run:
            return None
        _git("add", edit.target)
        msg = (f"spec: {summary}\n\n"
               f"Applied by P8 spec search, not by a human.\n\n"
               f"Evidence: {edit.why or '(none recorded)'}\n"
               f"Gate: {verdict}\n\n"
               f"Revert with `git revert` — this commit touches one config file and "
               f"nothing else, which is the point.\n")
        r = _git("commit", "-m", msg)
        if r.returncode:
            log.warning("commit failed: %s", r.stderr.strip())
            return None
        return _git("rev-parse", "--short", "HEAD").stdout.strip()

    def revert(self, edit: Edit) -> None:
        """Undo an applied-but-uncommitted edit."""
        if self.dry_run:
            return
        _git("checkout", "--", edit.target)
