"""Install each quarantined repo INSIDE ITS OWN virtual environment.

Why not one environment for all of them: 58 repos disagree about torch, numpy and
transformers, and the last one to install wins. Nimbus's venv would end up holding
whatever survived, which is how a working project quietly stops working.

So: one venv per repo under quarantine/.envs. They cannot see each other and none can
see E:\\PA\\.venv.

THE RISK, STATED RATHER THAN HIDDEN. `pip install` executes code from the package being
installed — setup.py runs before anything has been read. That is the real supply-chain
exposure and it is being accepted deliberately here. It is confined to a throwaway venv,
the rejected tier is skipped entirely, and npm runs with --ignore-scripts because
postinstall hooks are the classic vector and reading code does not require running them.

  uv run scripts/quarantine_install.py                 approved tier
  uv run scripts/quarantine_install.py --include-other  plus the unclassified ones
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
QUAR = ROOT / "quarantine"
ENVS = QUAR / ".envs"
console = Console()


def manifest(d: Path) -> tuple[str, list[str]]:
    """What kind of project is this, and what installs it?"""
    for name in ("requirements.txt", "requirements-dev.txt", "requirements/base.txt"):
        p = d / name
        if p.is_file():
            return "python", ["-r", str(p)]
    if (d / "pyproject.toml").is_file() or (d / "setup.py").is_file():
        return "python", [str(d)]
    if (d / "package.json").is_file():
        return "node", []
    return "none", []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-other", action="store_true")
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()

    log_path = QUAR / "clone_log.json"
    if not log_path.exists():
        console.print("[red]No clone log — run scripts/quarantine_clone.ps1 first.[/red]")
        return 1
    # utf-8-sig: PowerShell's Set-Content -Encoding utf8 writes a BOM, and json.loads
    # refuses it. Reading with -sig strips it and is harmless on files without one.
    clones = json.loads(log_path.read_text(encoding="utf-8-sig"))
    tiers = {"approved"} | ({"other"} if args.include_other else set())
    targets = [c for c in clones if c.get("status") == "ok" and c.get("tier") in tiers]

    ENVS.mkdir(parents=True, exist_ok=True)
    results = []

    for i, c in enumerate(targets, 1):
        repo = c["repo"]
        d = QUAR / repo.replace("/", "__")
        if not d.is_dir():
            continue
        kind, target = manifest(d)
        if kind == "none":
            results.append({"repo": repo, "kind": "none", "status": "nothing to install"})
            console.print(f"[dim][{i}/{len(targets)}] {repo} — no manifest[/dim]")
            continue

        t0 = time.perf_counter()
        if kind == "python":
            venv = ENVS / repo.replace("/", "__")
            console.print(f"[{i}/{len(targets)}] {repo} — python")
            subprocess.run(["uv", "venv", str(venv), "--quiet"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
            py = venv / "Scripts" / "python.exe"
            try:
                r = subprocess.run(["uv", "pip", "install", "--python", str(py), *target],
                                   capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=args.timeout)
                ok = r.returncode == 0
                note = (r.stderr or r.stdout or "").strip().splitlines()
                note = note[-1][:90] if note else ""
            except subprocess.TimeoutExpired:
                ok, note = False, f"timeout after {args.timeout}s"
        else:
            console.print(f"[{i}/{len(targets)}] {repo} — node (--ignore-scripts)")
            try:
                r = subprocess.run(["npm", "install", "--ignore-scripts", "--no-audit",
                                    "--no-fund"], cwd=d, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                   timeout=args.timeout, shell=True)
                ok = r.returncode == 0
                note = (r.stderr or "").strip().splitlines()
                note = note[-1][:90] if note else ""
            except subprocess.TimeoutExpired:
                ok, note = False, f"timeout after {args.timeout}s"

        results.append({"repo": repo, "kind": kind,
                        "status": "installed" if ok else "failed",
                        "s": round(time.perf_counter() - t0),
                        "note": note})

    (QUAR / "install_log.json").write_text(json.dumps(results, indent=1),
                                           encoding="utf-8")

    t = Table(title=f"Quarantine install — {len(results)} repos")
    for col in ("repo", "kind", "status", "s", "note"):
        t.add_column(col, overflow="fold", justify="right" if col == "s" else "left")
    for r in results:
        colour = {"installed": "green", "failed": "red"}.get(r["status"], "dim")
        t.add_row(r["repo"], r["kind"], f"[{colour}]{r['status']}[/{colour}]",
                  str(r.get("s", "")), (r.get("note") or "")[:60])
    console.print(t)

    done = sum(1 for r in results if r["status"] == "installed")
    console.print(f"\n[bold]{done}/{len(results)} installed[/bold] into isolated venvs "
                  f"at {ENVS.relative_to(ROOT)}")
    console.print("[dim]Nimbus's own environment was not touched. Failures are normal: "
                  "many of these need CUDA, system libraries, or a different Python.[/dim]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
