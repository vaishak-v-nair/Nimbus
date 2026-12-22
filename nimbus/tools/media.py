"""Pack: video, by voice. The first capability that runs third-party code.

Everything else in the tool layer is ours. These call moviepy — a quarantined MIT
library in its own interpreter, its own process, bounded to NIMBUS_MEDIA and driven by
typed operations. See nimbus/external.py for why the model never writes code.

---------------------------------------------------------------------------
WHY THESE ARE SAFE CLASS, WHEN dev.py's WRITES ARE CONFIRM

The dev pack asks before writing because it can destroy source code you cannot get
back. The obvious move here was to copy that and make every video operation CONFIRM.

But a confirmation on every "trim that clip" is a tax on the common case, and a
confirmation people say yes to reflexively is worse than none — it trains the reflex
that GATE-M3 depends on staying sharp.

So the danger is removed instead of gated: **these tools never overwrite anything.**
If the output name is taken, a numeric suffix is added. There is no delete operation
and no in-place edit. The worst outcome of a misheard command is a file you did not
want, next to the one you did — which is untidy, not destructive.

That is the better trade whenever it is available: a tool that CANNOT do damage does
not need permission to run.
"""

from __future__ import annotations

from pathlib import Path

from ..external import ExternalRunner, OutsideMediaWorkspace, media_root
from .base import Risk, registry

PACK = "media"
_runner = ExternalRunner()


def _unique(name: str) -> str:
    """Never overwrite. 'cut.mp4' becomes 'cut-2.mp4' if taken.

    This is what lets every tool here be SAFE class rather than CONFIRM.
    """
    root = media_root()
    p = (root / name).resolve()
    if not p.exists():
        return name
    stem, suffix = p.stem, p.suffix
    for i in range(2, 500):
        cand = p.with_name(f"{stem}-{i}{suffix}")
        if not cand.exists():
            return cand.name
    raise ValueError("too many files with that name already")


def _need_runner() -> None:
    if not _runner.available():
        raise RuntimeError("The video tools aren't installed on this machine yet.")


@registry.tool(
    name="video_info", pack=PACK, risk=Risk.SAFE,
    description=("Get the length, dimensions and frame rate of a video file in the "
                 "media folder. Use before trimming so the times make sense."),
    parameters={
        "type": "object",
        "properties": {"file": {"type": "string",
                                "description": "filename, e.g. 'holiday.mp4'"}},
        "required": ["file"],
    },
)
def video_info(file: str) -> dict:
    _need_runner()
    r = _runner.call("probe", inputs=[file])
    if not r.ok:
        raise ValueError(r.error)
    d = r.detail or {}
    secs = int(d.get("duration", 0))
    mins, rem = divmod(secs, 60)
    return {"file": Path(file).name,
            "length": f"{mins} minutes {rem} seconds" if mins else f"{rem} seconds",
            "seconds": d.get("duration"),
            "width": (d.get("size") or [0, 0])[0],
            "height": (d.get("size") or [0, 0])[1],
            "fps": d.get("fps"),
            "has_sound": d.get("has_audio")}


@registry.tool(
    name="trim_video", pack=PACK, risk=Risk.SAFE,
    description=("Cut a section out of a video and save it as a new file. Times are in "
                 "seconds from the start. Never changes the original."),
    parameters={
        "type": "object",
        "properties": {
            "file": {"type": "string"},
            "start": {"type": "number", "description": "seconds from the start"},
            "end": {"type": "number", "description": "seconds from the start"},
            "save_as": {"type": "string", "description": "new filename, optional"},
        },
        "required": ["file", "start", "end"],
    },
)
def trim_video(file: str, start: float, end: float, save_as: str = "") -> dict:
    _need_runner()
    out = _unique(save_as or f"{Path(file).stem}-trimmed{Path(file).suffix or '.mp4'}")
    r = _runner.call("trim", inputs=[file], output=out,
                     params={"start": float(start), "end": float(end)})
    if not r.ok:
        raise ValueError(r.error)
    return {"saved_as": Path(r.output).name,
            "kept_seconds": round(float(end) - float(start), 1),
            "took_seconds": round(r.seconds)}


@registry.tool(
    name="resize_video", pack=PACK, risk=Risk.SAFE,
    description=("Make a video narrower or wider, saving a new file. Height follows "
                 "automatically so nothing is stretched."),
    parameters={
        "type": "object",
        "properties": {
            "file": {"type": "string"},
            "width": {"type": "integer", "description": "new width in pixels"},
            "save_as": {"type": "string"},
        },
        "required": ["file", "width"],
    },
)
def resize_video(file: str, width: int, save_as: str = "") -> dict:
    _need_runner()
    w = int(width)
    if not 64 <= w <= 7680:
        raise ValueError("that width isn't sensible")
    out = _unique(save_as or f"{Path(file).stem}-{w}w{Path(file).suffix or '.mp4'}")
    r = _runner.call("resize", inputs=[file], output=out, params={"width": w})
    if not r.ok:
        raise ValueError(r.error)
    return {"saved_as": Path(r.output).name, "width": w,
            "took_seconds": round(r.seconds)}


@registry.tool(
    name="join_videos", pack=PACK, risk=Risk.SAFE,
    description="Join two or more videos end to end into one new file.",
    parameters={
        "type": "object",
        "properties": {
            "files": {"type": "array", "items": {"type": "string"},
                      "description": "filenames in the order they should play"},
            "save_as": {"type": "string"},
        },
        "required": ["files"],
    },
)
def join_videos(files: list[str], save_as: str = "") -> dict:
    _need_runner()
    if not isinstance(files, list) or len(files) < 2:
        raise ValueError("I need at least two files to join")
    out = _unique(save_as or "joined.mp4")
    r = _runner.call("concat", inputs=list(files), output=out)
    if not r.ok:
        raise ValueError(r.error)
    return {"saved_as": Path(r.output).name, "joined": len(files),
            "took_seconds": round(r.seconds)}


@registry.tool(
    name="extract_audio", pack=PACK, risk=Risk.SAFE,
    description="Pull the sound out of a video and save it as an audio file.",
    parameters={
        "type": "object",
        "properties": {"file": {"type": "string"}, "save_as": {"type": "string"}},
        "required": ["file"],
    },
)
def extract_audio(file: str, save_as: str = "") -> dict:
    _need_runner()
    out = _unique(save_as or f"{Path(file).stem}.mp3")
    r = _runner.call("extract_audio", inputs=[file], output=out)
    if not r.ok:
        raise ValueError(r.error)
    return {"saved_as": Path(r.output).name, "took_seconds": round(r.seconds)}


@registry.tool(
    name="grab_frame", pack=PACK, risk=Risk.SAFE,
    description=("Save a single frame from a video as an image — a thumbnail, or a "
                 "still from a particular moment."),
    parameters={
        "type": "object",
        "properties": {
            "file": {"type": "string"},
            "at": {"type": "number", "description": "seconds from the start"},
            "save_as": {"type": "string"},
        },
        "required": ["file"],
    },
)
def grab_frame(file: str, at: float = 0.0, save_as: str = "") -> dict:
    _need_runner()
    out = _unique(save_as or f"{Path(file).stem}-frame.png")
    r = _runner.call("thumbnail", inputs=[file], output=out, params={"at": float(at)})
    if not r.ok:
        raise ValueError(r.error)
    return {"saved_as": Path(r.output).name, "at_seconds": float(at)}


@registry.tool(
    name="list_videos", pack=PACK, risk=Risk.SAFE,
    description="List the video and audio files available to work on.",
    parameters={"type": "object", "properties": {}},
)
def list_videos() -> dict:
    try:
        root = media_root()
    except OutsideMediaWorkspace as e:
        raise ValueError(str(e)) from e
    out = []
    for p in sorted(root.iterdir()):
        if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm",
                                                ".avi", ".m4v", ".mp3", ".wav"}:
            out.append({"file": p.name, "mb": round(p.stat().st_size / 1e6, 1)})
    return {"count": len(out), "files": out[:40]}
