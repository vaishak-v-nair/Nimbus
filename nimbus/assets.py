"""What Nimbus needs on disk before it can hear and speak, and the .env it reads.

One owner for three things that used to live in a setup script, a comment and the
person's own patience: which files to download, whether they arrived intact, and which
speech model this machine can actually run.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
ENV = ROOT / ".env"
log = logging.getLogger("nimbus.assets")

Progress = Callable[[int, int], None]          # bytes so far, bytes in total


@dataclass(frozen=True)
class File:
    name: str
    url: str
    size: int
    sha256: str


_KOKORO = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
# Checksums taken from the files this project has been speaking with since July 2026.
VOICE = (
    File("kokoro-v1.0.onnx", _KOKORO + "kokoro-v1.0.onnx", 325_532_387,
         "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5"),
    File("voices-v1.0.bin", _KOKORO + "voices-v1.0.bin", 28_214_398,
         "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"),
)

# Roughly what each speech model weighs, for an honest progress bar.
EARS_BYTES = {"base.en": 148_000_000, "small.en": 487_000_000, "medium.en": 1_530_000_000,
              "large-v3-turbo": 1_620_000_000}


def use_local_cache() -> None:
    """Keep the speech model inside Nimbus's own folder, so uninstalling removes it.

    Someone who already set HF_HOME has a cache they chose; that one is left alone.
    Must run before huggingface_hub is imported: it reads these once.
    """
    if not (os.environ.get("HF_HOME") or os.environ.get("HF_HUB_CACHE")):
        os.environ["HF_HOME"] = str(MODELS / "huggingface")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


# ---------- the voice ----------

def voice_ready() -> bool:
    return all((MODELS / f.name).is_file() and (MODELS / f.name).stat().st_size == f.size
               for f in VOICE)


def _digest(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def fetch(f: File, folder: Path = MODELS, progress: Progress | None = None) -> Path:
    """Download one file, resuming a broken attempt, and keep it only if it is intact."""
    import httpx

    folder.mkdir(parents=True, exist_ok=True)
    dest, part = folder / f.name, folder / (f.name + ".part")
    if dest.is_file() and dest.stat().st_size == f.size:
        if progress:
            progress(f.size, f.size)
        return dest
    have = part.stat().st_size if part.exists() else 0
    if have > f.size:
        part.unlink()
        have = 0
    if have < f.size:
        headers = {"Range": f"bytes={have}-"} if have else {}
        with httpx.stream("GET", f.url, headers=headers, follow_redirects=True,
                          timeout=httpx.Timeout(30, read=60)) as r:
            r.raise_for_status()
            if r.status_code != 206:           # the server ignored Range: start again
                have = 0
            with part.open("ab" if have else "wb") as out:
                for chunk in r.iter_bytes(1 << 18):
                    out.write(chunk)
                    have += len(chunk)
                    if progress:
                        progress(have, f.size)
    if have != f.size or _digest(part) != f.sha256:
        part.unlink(missing_ok=True)
        raise OSError(f"{f.name} arrived damaged. Try the download again.")
    part.replace(dest)
    return dest


def fetch_voice(progress: Progress | None = None) -> None:
    total, before = sum(f.size for f in VOICE), 0
    for f in VOICE:
        fetch(f, progress=(lambda n, _t, b=before: progress(b + n, total)) if progress else None)
        before += f.size


# ---------- the ears ----------

def has_gpu() -> bool:
    """An NVIDIA card with room for the larger model, AND the libraries to use it."""
    smi = shutil.which("nvidia-smi")
    if not smi or not _cublas():
        return False
    try:
        out = subprocess.run([smi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout
        return max(int(x) for x in out.split()) >= 4000
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False


def _cublas() -> bool:
    """From the `cuda` extra, or from torch if the training packages are installed."""
    import ctypes
    from importlib import metadata

    try:
        metadata.version("nvidia-cublas-cu12")
        return True
    except metadata.PackageNotFoundError:
        pass
    try:
        import ctranslate2  # noqa: F401 - importing it makes torch's copy findable

        ctypes.CDLL("cublas64_12.dll" if os.name == "nt" else "libcublas.so.12")
        return True
    except (ImportError, OSError):
        return False


def ears_model() -> str:
    """The speech model to use. A choice in .env always wins."""
    chosen = os.environ.get("SMOKE_STT_MODEL")
    if chosen:
        return chosen
    if os.environ.get("NIMBUS_LANG", "en").lower() != "en":
        return "large-v3-turbo"          # the .en models cannot hear other languages
    return "medium.en" if has_gpu() else CPU_EARS


CPU_EARS = "small.en"


def ears_ready(model: str | None = None) -> bool:
    use_local_cache()
    from faster_whisper import download_model

    try:
        download_model(model or ears_model(), local_files_only=True)
        return True
    except Exception:  # noqa: BLE001 - every failure here means "not on disk"
        return False


def fetch_ears(model: str | None = None) -> str:
    use_local_cache()
    from faster_whisper import download_model

    return download_model(model or ears_model())


def ears_bytes() -> int:
    """How much of any speech model is on disk. For the progress bar only."""
    use_local_cache()
    home = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ["HF_HOME"]) / "hub")
    name = ears_model().replace("/", "--")
    n = 0
    for p in home.glob(f"models--*{name}/blobs/*"):
        try:
            n += p.stat().st_size
        except OSError:
            pass                    # renamed between listing and asking
    return n


# ---------- .env ----------

_NAME = re.compile(r"[A-Z][A-Z0-9_]*")
_VALUE = re.compile(r"[A-Za-z0-9_.:/@+=~-]*")


def save_env(name: str, value: str, path: Path | None = None) -> None:
    """Set one line of .env and leave every other line exactly as it was.

    The value is restricted to what keys and switches are made of. A newline in a
    pasted key would otherwise write a second setting of the paster's choosing.
    """
    if not _NAME.fullmatch(name) or not _VALUE.fullmatch(value):
        raise ValueError("that does not look like a key")
    path = path or ENV
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    line = f"{name}={value}"
    pattern = re.compile(rf"^[ \t]*(?:export[ \t]+)?{name}[ \t]*=.*$", re.M)
    if pattern.search(text):
        text = pattern.sub(lambda _m: line, text)
    else:
        text += ("" if not text or text.endswith("\n") else "\n") + line + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)
    os.environ[name] = value
