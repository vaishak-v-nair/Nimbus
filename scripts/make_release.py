"""Build dist/nimbus-windows.zip, its checksum and its notes, from the current commit.

From git, not from the folder: only committed files go in, so nothing private that is
lying around in a checkout can end up in a download.

  python scripts/make_release.py --tag v0.1.0 [--window "path/Nimbus HUD.exe"]
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"


def notes(version: str) -> str:
    """This version's part of CHANGELOG.md. No entry, no release."""
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    m = re.search(rf"^## {re.escape(version)}\b.*?\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not m or not m[1].strip():
        sys.exit(f"CHANGELOG.md says nothing about {version}")
    return m[1].strip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--window", type=Path)
    args = ap.parse_args()
    version = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text("utf-8"),
                        re.M)[1]
    if args.tag != f"v{version}":
        sys.exit(f"the tag is {args.tag} but pyproject.toml says {version}")
    text = notes(version)
    if args.window and not args.window.is_file():
        sys.exit(f"no window at {args.window}")

    DIST.mkdir(exist_ok=True)
    out = DIST / "nimbus-windows.zip"
    subprocess.run(["git", "archive", "--format=zip", "--prefix=Nimbus/", "-o", str(out),
                    "HEAD"], cwd=ROOT, check=True)
    if args.window:
        with zipfile.ZipFile(out, "a", zipfile.ZIP_DEFLATED) as z:
            z.write(args.window, "Nimbus/bin/Nimbus HUD.exe")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (DIST / "SHA256SUMS").write_text(f"{digest}  {out.name}\n", encoding="ascii", newline="\n")
    (DIST / "NOTES.md").write_text(text, encoding="utf-8", newline="\n")
    print(f"{out.name}  {out.stat().st_size / 1e6:.1f} MB  {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
