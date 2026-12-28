"""Pack: files. Named the way people name them, and every change can be taken back.

Nobody says a full path aloud, so "the budget file" is looked up here, on this PC. It
must match ONE file; two is a question, never a guess. The path found is fixed before
anything is asked, so "confirm" covers that file and no other.

Nothing is overwritten. Deleting means the Recycle Bin. Windows, installed programs, app
data and Nimbus's own folder are out of reach whatever is asked.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import time
from pathlib import Path

from .base import Risk, registry

PACK = "files"
ROOT = Path(__file__).resolve().parents[2]
UNDO = ROOT / "data" / "undo.json"
SEARCH_S = 4.0
_SKIP = {"node_modules", ".git", ".venv", "__pycache__", "AppData", "$Recycle.Bin"}
_FOLDERS = {"desktop": "Desktop", "documents": "Personal", "pictures": "My Pictures",
            "videos": "My Video", "music": "My Music",
            "downloads": "{374DE290-123F-4565-9164-39C4925E467B}"}


def places() -> dict[str, Path]:
    """The person's own folders, wherever Windows says they are (OneDrive moves them)."""
    out = {}
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows"
                            r"\CurrentVersion\Explorer\User Shell Folders") as k:
            for name, value in _FOLDERS.items():
                try:
                    out[name] = Path(os.path.expandvars(winreg.QueryValueEx(k, value)[0]))
                except OSError:
                    pass
    except ImportError:  # pragma: no cover
        pass
    for name in _FOLDERS:
        out.setdefault(name, Path.home() / name.title())
    return out


def _inside(p: Path, folder: Path) -> bool:
    return p == folder or folder in p.parents


def check_allowed(p: Path) -> Path:
    p = p.resolve()
    if str(p).startswith("\\\\"):
        raise PermissionError("That is on another computer, so I won't change it.")
    if p.parent == p:
        raise PermissionError("That is a whole drive. I won't touch it.")
    env = os.environ.get
    off = [ROOT, Path(env("SystemRoot", r"C:\Windows")), Path.home() / "AppData",
           *(Path(env(v)) for v in ("ProgramFiles", "ProgramFiles(x86)", "ProgramData") if env(v))]
    if any(_inside(p, o.resolve()) for o in off):
        raise PermissionError("That belongs to Windows or to a program, so I won't touch it.")
    if p == Path.home().resolve() or p in {q.resolve() for q in places().values()}:
        raise PermissionError("That is one of your main folders. I won't touch the whole of it.")
    return p


def _search(name: str, *, folders: bool) -> list[Path]:
    want = " ".join(re.sub(r"[^\w.]+", " ", name.lower()).split())
    if not want:
        return []
    exact, near, end = [], [], time.monotonic() + SEARCH_S
    for top in dict.fromkeys(places().values()):
        for here, dirs, files in os.walk(top):
            dirs[:] = [d for d in dirs if d not in _SKIP and not d.startswith(".")]
            for f in dirs if folders else files:
                n = " ".join(re.sub(r"[^\w.]+", " ", f.lower()).split())
                if want in (n, n.rsplit(".", 1)[0]):
                    exact.append(Path(here) / f)
                elif want in n:
                    near.append(Path(here) / f)
            if time.monotonic() > end:
                raise ValueError("I ran out of time looking. Tell me which folder it is in.")
    return exact or near


def resolve(name: str) -> Path:
    p = Path(name.strip().strip('"'))
    if p.is_absolute():
        return check_allowed(p)
    hits = _search(name, folders=False)
    if not hits:
        raise ValueError(f"I can't find a file called {name}.")
    if len(hits) > 1:
        raise ValueError(f"I found {len(hits)} files like that. Tell me more of the name.")
    return check_allowed(hits[0])


def resolve_folder(name: str) -> Path:
    plain = re.sub(r"^(my|the)\s+|\s+folder$", "", name.strip(), flags=re.I)
    if (known := places().get(plain.lower().rstrip("s") + "s") or places().get(plain.lower())):
        return known
    hits = _search(plain, folders=True)
    if len(hits) != 1:
        raise ValueError(f"I can't find a folder called {plain}." if not hits else
                         f"I found {len(hits)} folders called {plain}. Which one?")
    return check_allowed(hits[0])


def _clean_name(name: str) -> str:
    n = name.strip().rstrip(". ")
    if not n or re.search(r'[<>:"/\\|?*\x00-\x1f]', n) or re.fullmatch(
            r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", n, re.I):
        raise ValueError("Windows does not allow that name.")
    return n


def _free(p: Path) -> Path:
    if p.exists():
        raise ValueError(f"There is already something called {p.name} there.")
    return p


# ---------- taking it back ----------

def _history() -> list[dict]:
    try:
        return json.loads(UNDO.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def _remember(op: str, before: Path | None, after: Path) -> None:
    rows = [*_history(), {"op": op, "from": str(before or ""), "to": str(after)}][-20:]
    UNDO.parent.mkdir(parents=True, exist_ok=True)
    UNDO.write_text(json.dumps(rows), encoding="utf-8")


def recycle(p: Path) -> None:
    """To the Recycle Bin. If this drive has none, Windows asks before losing anything."""
    from ctypes import wintypes as w

    class Op(ctypes.Structure):
        _fields_ = [("hwnd", w.HWND), ("func", w.UINT), ("src", w.LPCWSTR), ("dst", w.LPCWSTR),
                    ("flags", w.WORD), ("aborted", w.BOOL), ("map", ctypes.c_void_p),
                    ("title", w.LPCWSTR)]

    # ALLOWUNDO | NOCONFIRMATION | SILENT | NOERRORUI | WANTNUKEWARNING
    op = Op(None, 3, str(p) + "\0", None, 0x40 | 0x10 | 0x4 | 0x400 | 0x4000, False, None, None)
    code = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    if code or op.aborted or p.exists():
        raise OSError(f"Windows would not move {p.name} to the Recycle Bin.")


# ---------- the tools ----------

def _bind(args: dict) -> dict:
    p = resolve(str(args.get("file") or args.get("path") or ""))
    return {"path": str(p), "name": p.name, "folder": p.parent.name or str(p.parent)}


def _bind_delete(args: dict) -> dict:
    return _bind({"file": args.get("path", "")})


_FILE = {"type": "string", "description": "the file's name as they said it, or a full path"}


@registry.tool(
    name="delete_file", pack=PACK, risk=Risk.CONFIRM, prepare=_bind_delete,
    description="Move one file to the Recycle Bin. Requires spoken confirmation.",
    parameters={"type": "object", "properties": {"path": _FILE}, "required": ["path"]},
    confirm_template="Move {args[name]}, in {args[folder]}, to the Recycle Bin? Say confirm.",
)
def delete_file(path: str) -> str:
    p = check_allowed(Path(path))
    if not p.is_file():
        raise FileNotFoundError("that file is not there")
    recycle(p)
    return f"{p.name} is in the Recycle Bin."


@registry.tool(
    name="move_file", pack=PACK, prepare=_bind,
    description="Move a file to another folder: 'move the invoice to Documents'.",
    parameters={"type": "object", "properties": {
        "file": _FILE, "to": {"type": "string", "description": "the folder's name"}},
        "required": ["file", "to"]},
)
def move_file(path: str, to: str) -> str:
    src, folder = check_allowed(Path(path)), resolve_folder(to)
    dst = _free(folder / src.name)
    shutil.move(str(src), str(dst))
    _remember("move", src, dst)
    return f"Moved {src.name} to {folder.name}. Say undo that to put it back."


@registry.tool(
    name="copy_file", pack=PACK, prepare=_bind,
    description="Copy a file into another folder.",
    parameters={"type": "object", "properties": {
        "file": _FILE, "to": {"type": "string", "description": "the folder's name"}},
        "required": ["file", "to"]},
)
def copy_file(path: str, to: str) -> str:
    src, folder = check_allowed(Path(path)), resolve_folder(to)
    dst = _free(folder / src.name)
    shutil.copy2(src, dst)
    _remember("copy", src, dst)
    return f"Copied {src.name} to {folder.name}."


@registry.tool(
    name="rename_file", pack=PACK, prepare=_bind,
    description="Give a file a new name.",
    parameters={"type": "object", "properties": {
        "file": _FILE, "new_name": {"type": "string"}}, "required": ["file", "new_name"]},
)
def rename_file(path: str, new_name: str) -> str:
    src, n = check_allowed(Path(path)), _clean_name(new_name)
    if not Path(n).suffix:
        n += src.suffix
    elif Path(n).suffix.lower() != src.suffix.lower():
        raise ValueError("I won't change what kind of file it is.")
    dst = _free(src.with_name(n))
    src.rename(dst)
    _remember("move", src, dst)
    return f"Renamed it to {n}. Say undo that to change it back."


@registry.tool(
    name="new_folder", pack=PACK,
    description="Make a new folder: 'make a folder called Taxes in Documents'.",
    parameters={"type": "object", "properties": {
        "name": {"type": "string"},
        "where": {"type": "string", "description": "default Desktop"}}, "required": ["name"]},
)
def new_folder(name: str, where: str = "Desktop") -> str:
    folder = resolve_folder(where or "Desktop")
    p = _free(folder / _clean_name(name))
    p.mkdir()
    _remember("mkdir", None, p)
    return f"Made a folder called {p.name} in {folder.name}."


@registry.tool(
    name="undo_last", pack=PACK,
    description=("Take back the last FILE Nimbus moved, copied or renamed, or folder it "
                 "made: 'undo that move', 'put the file back'. Not for undoing typing."),
    parameters={"type": "object", "properties": {}},
)
def undo_last() -> str:
    rows = _history()
    if not rows:
        return "There is nothing of mine to undo. Deleted files are in the Recycle Bin."
    row = rows[-1]
    after, before = Path(row["to"]), Path(row["from"]) if row["from"] else None
    if not after.exists():
        said = f"{after.name} is no longer where I left it, so I can't undo that."
    elif row["op"] == "move":
        shutil.move(str(after), str(_free(before)))
        said = f"{before.name} is back in {before.parent.name}."
    elif row["op"] == "copy":
        recycle(after)
        said = f"The copy of {after.name} is in the Recycle Bin."
    else:
        try:
            after.rmdir()                   # only ever an empty one
            said = f"Removed the folder {after.name}."
        except OSError:
            raise ValueError(f"{after.name} has things in it now, so I left it.") from None
    UNDO.write_text(json.dumps(rows[:-1]), encoding="utf-8")
    return said
