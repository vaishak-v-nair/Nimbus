"""Run a quarantined third-party tool as a subprocess. The first real external executor.

nimbus/capability.py can ROUTE to moviepy. This is what actually calls it — and the
gap between those two is where the danger lives, so this file is mostly refusals.

---------------------------------------------------------------------------
THE RULE THAT SHAPES EVERYTHING: NO MODEL-AUTHORED CODE, EVER.

The tempting design is to let the model write moviepy code and exec it. moviepy is a
Python library, the model knows Python, and it would work on the first try.

It is also arbitrary code execution driven by a speech transcript, on a channel
measured to mishear "nimbus" as "limbus". There is no sandbox here that makes that
acceptable, so the answer is not a better sandbox — it is that the model never writes
code at all.

Instead: a fixed set of TYPED OPERATIONS. The model chooses `trim` and supplies numbers.
Nimbus owns the script. The blast radius of "trim from 3.0 to 7.5" is knowable; the
blast radius of "here is some Python" is not.

Same shape as nimbus/applier.py, and for the same reason.

---------------------------------------------------------------------------
ISOLATION, IN FOUR LAYERS

  own interpreter   quarantine/.envs/<repo> — moviepy's dependencies cannot reach ours
  own process       a crash, a hang or a segfault takes down a subprocess, not Nimbus
  bounded paths     every input and output resolved and proven inside NIMBUS_MEDIA
  bounded time      a timeout, because video work hangs and a hung assistant is dead

What this deliberately does NOT claim: it is not a security sandbox. moviepy runs with
your user's privileges. The protection is that it only ever receives OUR script with
VALIDATED arguments — never anything a model or a transcript composed.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUARANTINE = ROOT / "quarantine"
ENVS = QUARANTINE / ".envs"

log = logging.getLogger("nimbus.external")

DEFAULT_TIMEOUT = 300.0
# Formats we will read or write. An allow-list, because the point of a media workspace
# is that it holds media - being asked to "trim" a .py file is a sign something is wrong.
MEDIA_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v",
                  ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg",
                  ".png", ".jpg", ".jpeg", ".gif"}


class OutsideMediaWorkspace(PermissionError):
    pass


class UnknownOperation(ValueError):
    pass


@dataclass
class Result:
    ok: bool
    output: str = ""          # path to what was produced, if anything
    detail: dict | None = None
    error: str = ""
    seconds: float = 0.0


def media_root() -> Path:
    """The only directory these tools may read from or write to.

    Separate from NIMBUS_WORKSPACE on purpose: the folder holding your source code and
    the folder holding your video files are different folders, and a video tool has no
    business in the first one.
    """
    raw = os.environ.get("NIMBUS_MEDIA", "").strip().strip('"')
    if not raw:
        raise OutsideMediaWorkspace(
            "No media workspace is set. Point NIMBUS_MEDIA at the folder holding "
            "the video files I may work on.")
    p = Path(raw).expanduser().resolve()
    if not p.is_dir():
        raise OutsideMediaWorkspace(f"NIMBUS_MEDIA is not a directory: {p}")
    return p


def _inside(path: str, *, must_exist: bool) -> Path:
    """Resolve first, then prove containment. Resolution first is the whole point:
    a string prefix check is defeated by `..`, by a symlink and by an absolute path."""
    root = media_root()
    p = Path(path)
    p = (root / p) if not p.is_absolute() else p
    p = p.expanduser().resolve()
    if p != root and root not in p.parents:
        raise OutsideMediaWorkspace(f"{p} is outside the media workspace ({root}).")
    if p.suffix.lower() not in MEDIA_SUFFIXES:
        raise OutsideMediaWorkspace(f"{p.suffix or 'that'} is not a media file.")
    if must_exist and not p.is_file():
        raise FileNotFoundError(f"No file at {p}")
    return p


# ---------------------------------------------------------------------------
# The operations. Each is OUR script; the model only ever fills in the numbers.
#
# moviepy 2.x API: subclipped(), resized(), with_volume_scaled(). The 1.x names
# (subclip, resize) are gone, and using them fails at runtime rather than at import,
# which is exactly the kind of thing that only shows up when a user tries it.

_PROBE = """
import json, sys
from moviepy import VideoFileClip
with VideoFileClip(sys.argv[1]) as c:
    print(json.dumps({"duration": round(c.duration, 3), "fps": c.fps,
                      "size": list(c.size),
                      "has_audio": c.audio is not None}))
"""

_TRIM = """
import sys
from moviepy import VideoFileClip
src, dst, start, end = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
with VideoFileClip(src) as c:
    end = min(end, c.duration)
    if start >= end:
        raise SystemExit(f"start {start} is not before end {end} (clip is {c.duration}s)")
    with c.subclipped(start, end) as out:
        out.write_videofile(dst, logger=None)
print(dst)
"""

_CONCAT = """
import sys
from moviepy import VideoFileClip, concatenate_videoclips
dst, srcs = sys.argv[1], sys.argv[2:]
clips = [VideoFileClip(s) for s in srcs]
try:
    # method="compose" so clips of different sizes do not silently crop each other.
    final = concatenate_videoclips(clips, method="compose")
    final.write_videofile(dst, logger=None)
    final.close()
finally:
    for c in clips:
        c.close()
print(dst)
"""

_EXTRACT_AUDIO = """
import sys
from moviepy import VideoFileClip
src, dst = sys.argv[1], sys.argv[2]
with VideoFileClip(src) as c:
    if c.audio is None:
        raise SystemExit("that video has no audio track")
    c.audio.write_audiofile(dst, logger=None)
print(dst)
"""

_RESIZE = """
import sys
from moviepy import VideoFileClip
src, dst, width = sys.argv[1], sys.argv[2], int(sys.argv[3])
with VideoFileClip(src) as c:
    with c.resized(width=width) as out:
        out.write_videofile(dst, logger=None)
print(dst)
"""

_THUMBNAIL = """
import sys
from moviepy import VideoFileClip
src, dst, at = sys.argv[1], sys.argv[2], float(sys.argv[3])
with VideoFileClip(src) as c:
    c.save_frame(dst, t=min(at, max(c.duration - 0.05, 0)))
print(dst)
"""

OPS: dict[str, dict] = {
    "probe":         {"script": _PROBE,         "inputs": 1, "output": False},
    "trim":          {"script": _TRIM,          "inputs": 1, "output": True},
    "concat":        {"script": _CONCAT,        "inputs": "many", "output": True},
    "extract_audio": {"script": _EXTRACT_AUDIO, "inputs": 1, "output": True},
    "resize":        {"script": _RESIZE,        "inputs": 1, "output": True},
    "thumbnail":     {"script": _THUMBNAIL,     "inputs": 1, "output": True},
}


class ExternalRunner:
    """Invoke one quarantined tool, in its own interpreter, on validated arguments."""

    def __init__(self, venv: str = "Zulko__moviepy", *,
                 timeout: float = DEFAULT_TIMEOUT) -> None:
        self.venv = venv
        self.timeout = timeout

    @property
    def python(self) -> Path:
        return ENVS / self.venv / "Scripts" / "python.exe"

    def available(self) -> bool:
        return self.python.is_file()

    def _run(self, script: str, args: list[str]) -> tuple[bool, str, str]:
        # The script is written to a temp file rather than passed with -c: -c mangles
        # newlines on Windows and turns a syntax error into an unreadable one.
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                         encoding="utf-8") as f:
            f.write(script)
            path = f.name
        try:
            r = subprocess.run([str(self.python), path, *args],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=self.timeout)
            return r.returncode == 0, (r.stdout or "").strip(), (r.stderr or "").strip()
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def call(self, op: str, *, inputs: list[str], output: str = "",
             params: dict | None = None) -> Result:
        """Run one typed operation. Every path is validated before anything starts."""
        import time

        t0 = time.perf_counter()
        params = params or {}
        if op not in OPS:
            return Result(False, error=f"unknown operation {op!r}", seconds=0.0)
        spec = OPS[op]

        if not self.available():
            return Result(False, error=(f"{self.venv} is not installed — run "
                                        f"scripts/quarantine_install.py"))
        try:
            src = [str(_inside(i, must_exist=True)) for i in inputs]
            if not src:
                return Result(False, error="no input file given")
            if spec["inputs"] == 1 and len(src) != 1:
                return Result(False, error=f"{op} takes exactly one input")
            dst = str(_inside(output, must_exist=False)) if spec["output"] else ""
            if spec["output"] and not output:
                return Result(False, error=f"{op} needs an output filename")
        except (OutsideMediaWorkspace, FileNotFoundError) as e:
            return Result(False, error=str(e), seconds=time.perf_counter() - t0)

        # Argument order is fixed per operation, and every value is coerced to a number
        # before it reaches the command line. A string cannot arrive where a float is
        # expected, so there is nothing for a transcript to smuggle through.
        if op == "probe":
            args = src
        elif op == "trim":
            args = [src[0], dst, str(float(params.get("start", 0))),
                    str(float(params.get("end", 0)))]
        elif op == "concat":
            args = [dst, *src]
        elif op == "resize":
            args = [src[0], dst, str(int(params.get("width", 720)))]
        elif op == "thumbnail":
            args = [src[0], dst, str(float(params.get("at", 0)))]
        else:
            args = [src[0], dst]

        ok, out, err = self._run(spec["script"], args)
        took = time.perf_counter() - t0
        if not ok:
            tail = (err.splitlines() or [""])[-1][:200]
            return Result(False, error=tail or "the tool failed", seconds=took)
        if op == "probe":
            try:
                return Result(True, detail=json.loads(out), seconds=took)
            except json.JSONDecodeError:
                return Result(False, error="could not read the probe output", seconds=took)
        produced = Path(dst)
        if not produced.is_file():
            return Result(False, error="the tool reported success but wrote no file",
                          seconds=took)
        return Result(True, output=str(produced),
                      detail={"bytes": produced.stat().st_size}, seconds=took)


def speakable(op: str, r: Result) -> str:
    """What Nimbus says out loud. No paths read aloud, no stack traces."""
    if not r.ok:
        return f"I couldn't do that. {r.error}"
    if op == "probe" and r.detail:
        d = r.detail
        mins, secs = divmod(int(d.get("duration", 0)), 60)
        length = f"{mins} minutes {secs} seconds" if mins else f"{secs} seconds"
        w, h = (d.get("size") or [0, 0])[:2]
        audio = "with sound" if d.get("has_audio") else "with no sound"
        return f"It's {length}, {w} by {h}, {audio}."
    name = Path(r.output).name if r.output else "the file"
    mb = (r.detail or {}).get("bytes", 0) / 1e6
    return f"Done — {name}, {mb:.1f} megabytes, in {r.seconds:.0f} seconds."
