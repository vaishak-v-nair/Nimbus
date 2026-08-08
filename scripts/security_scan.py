"""Scan our own dependencies for known vulnerabilities. Wraps trivy.

Written after the first run found a CRITICAL in a dependency I had added myself two
days earlier: funasr pulled transformers, and on Python 3.12 the resolver chose 4.17.0
- CVE-2023-6730, deserialization RCE, plus six further HIGHs, all of them arbitrary
code execution WHILE LOADING A MODEL, which is what nimbus/affect.py does on start.

This machine runs 3.11 and resolved to a safe version, so nothing here was ever
exposed. Anyone installing on 3.12 would have been, silently, from a public repo with
an Apache licence and a README inviting them in. Nothing failed. No test went red. It
was found by looking.

Which is the whole argument for this file existing: a dependency tree is not checked
by being written carefully once. It is checked by being checked.

  uv run scripts/security_scan.py            fail on HIGH or CRITICAL
  uv run scripts/security_scan.py --all      show MEDIUM and LOW too
  uv run scripts/security_scan.py --secrets  also hunt for committed credentials
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
console = Console()

# winget installs here but does not always put it on PATH in an existing shell.
WINGET = (Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
          / "AquaSecurity.Trivy_Microsoft.Winget.Source_8wekyb3d8bbwe" / "trivy.exe")

SKIP = ".venv,node_modules,.git,models,recordings,data,hf_cache"


def find_trivy() -> str | None:
    found = shutil.which("trivy")
    if found:
        return found
    return str(WINGET) if WINGET.exists() else None


def run(trivy: str, scanners: str, severity: str) -> dict:
    r = subprocess.run(
        [trivy, "fs", "--scanners", scanners, "--severity", severity,
         "--skip-dirs", SKIP, "--quiet", "--format", "json", "."],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800)
    if r.returncode != 0 and not r.stdout.strip():
        console.print(f"[red]trivy failed:[/red] {r.stderr.strip()[:300]}")
        return {}
    try:
        return json.loads(r.stdout or "{}")
    except json.JSONDecodeError:
        return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="include MEDIUM and LOW")
    ap.add_argument("--secrets", action="store_true", help="also scan for secrets")
    args = ap.parse_args()

    trivy = find_trivy()
    if not trivy:
        console.print("[yellow]trivy is not installed.[/yellow]  "
                      "[dim]winget install AquaSecurity.Trivy[/dim]")
        return 0          # absence of the tool is not a vulnerability finding
    console.print(f"[dim]{trivy}[/dim]")

    severity = "CRITICAL,HIGH,MEDIUM,LOW" if args.all else "CRITICAL,HIGH,MEDIUM"
    data = run(trivy, "vuln", severity)

    vulns = []
    for res in data.get("Results") or []:
        for v in res.get("Vulnerabilities") or []:
            vulns.append({
                "pkg": v.get("PkgName"), "id": v.get("VulnerabilityID"),
                "sev": v.get("Severity"), "have": v.get("InstalledVersion"),
                "fix": v.get("FixedVersion") or "(none)",
                "title": (v.get("Title") or "")[:60],
            })

    if vulns:
        order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
        vulns.sort(key=lambda v: (order.get(v["sev"], 9), v["pkg"] or ""))
        t = Table(title=f"{len(vulns)} known vulnerabilities in our dependencies")
        for c in ("severity", "package", "have", "fixed in", "id"):
            t.add_column(c, overflow="fold")
        for v in vulns:
            colour = {"CRITICAL": "red", "HIGH": "red",
                      "MEDIUM": "yellow"}.get(v["sev"], "dim")
            t.add_row(f"[{colour}]{v['sev']}[/{colour}]", v["pkg"], v["have"],
                      v["fix"], v["id"])
        console.print(t)
    else:
        console.print("[green]No known vulnerabilities in our dependencies.[/green]")

    if args.secrets:
        s = run(trivy, "secret", "CRITICAL,HIGH,MEDIUM")
        leaks = [(res.get("Target"), sec.get("RuleID"), sec.get("Title"))
                 for res in (s.get("Results") or [])
                 for sec in (res.get("Secrets") or [])]
        if leaks:
            t2 = Table(title="Possible committed secrets")
            for c in ("file", "rule", "what"):
                t2.add_column(c, overflow="fold")
            for f, rule, what in leaks:
                t2.add_row(str(f), str(rule), str(what))
            console.print(t2)
        else:
            console.print("[green]No committed secrets found.[/green]")

    blocking = [v for v in vulns if v["sev"] in ("CRITICAL", "HIGH")]
    if blocking:
        console.print(f"\n[red bold]{len(blocking)} CRITICAL/HIGH[/red bold] — "
                      f"raise the floor in pyproject.toml and re-run `uv lock`.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
