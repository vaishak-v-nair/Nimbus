"""Verify that everything the routing table PROMISES actually exists.

Written the day I found that `qwen2.5:3b` - the local classifier, the $0 floor, the
last entry in every failover chain in config/models.yaml - was not installed. Ollama
was running, so every liveness check passed. The model simply was not there.

Nothing noticed, because nothing was looking. The classifier caught its own exception
and answered "no action"; action recall on the broad corpus fell to 7.5%; and I spent
days editing prompts to fix what was a missing 1.9GB download. A config file is a set
of claims about the world, and an unchecked claim is just a hope.

So this checks the claims:

  every model named in routes         can it actually be called
  every local/pinned model            is it INSTALLED, not merely served
  every task class                    does it still have a working failover chain

Exit code is non-zero if any task class has no working route, which makes this usable
as a gate before a mic test rather than a thing to read.

Run:  uv run scripts/preflight.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import httpx
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.router import Router  # noqa: E402

console = Console()


def installed_locally() -> set[str]:
    """What Ollama actually HAS, which is not the same as Ollama being up."""
    try:
        r = httpx.get("http://localhost:11434/api/tags", timeout=10)
        return {m["name"] for m in r.json().get("models", [])}
    except Exception:  # noqa: BLE001
        return set()


def check(router: Router, provider: str, model: str) -> tuple[bool, float, str]:
    t0 = time.perf_counter()
    try:
        router._client(provider).chat.completions.create(
            model=model, max_tokens=4, timeout=20,
            messages=[{"role": "user", "content": "say: ok"}],
        )
        return True, (time.perf_counter() - t0) * 1000, ""
    except Exception as e:  # noqa: BLE001
        return False, (time.perf_counter() - t0) * 1000, str(e)[:60]


def main() -> int:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)
    router = Router()

    local_models = installed_locally()
    local_providers = router.models.get("tiers", {}).get("local", [])

    console.print("[bold]Preflight[/bold] — checking that the routing table is true\n")

    # The local floor first, because it is the one that failed silently and the one
    # every other chain ends in. A missing local model is not a degraded mode, it is
    # the removal of the only tier that is guaranteed free and offline.
    for p in local_providers:
        pinned = router.caps["providers"][p].get("pinned_model", "")
        if not local_models:
            console.print(f"[red]LOCAL FLOOR MISSING[/red] — {p} serves no models at all.")
            console.print(f"[dim]  fix: ollama pull {pinned}[/dim]\n")
        elif pinned and pinned not in local_models:
            console.print(f"[red]LOCAL FLOOR MISSING[/red] — {p} is up but '{pinned}' "
                          f"is not installed. Has: {', '.join(sorted(local_models))}")
            console.print(f"[dim]  fix: ollama pull {pinned}[/dim]\n")
        else:
            console.print(f"[green]local floor ok[/green] — {p}/{pinned}\n")

    seen: dict[tuple[str, str], tuple[bool, float, str]] = {}
    broken: list[str] = []

    t = Table(title="Routes")
    for c in ("task", "provider/model", "ms", "status"):
        t.add_column(c, justify="right" if c == "ms" else "left")

    for task, chain in router.models.get("routes", {}).items():
        alive = 0
        for i, entry in enumerate(chain):
            p, m = entry["provider"], entry["model"]
            if not router.available(p):
                t.add_row(task if i == 0 else "", f"{p}/{m}"[:44], "-", "[dim]no key[/dim]")
                continue
            if (p, m) not in seen:
                seen[(p, m)] = check(router, p, m)
            ok, ms, err = seen[(p, m)]
            alive += ok
            t.add_row(task if i == 0 else "", f"{p}/{m}"[:44], f"{ms:,.0f}",
                      "[green]ok[/green]" if ok else f"[red]{err}[/red]")
        if alive == 0:
            broken.append(task)
        t.add_section()

    console.print(t)

    if broken:
        console.print(f"\n[red bold]{len(broken)} task class(es) have NO working route: "
                      f"{', '.join(broken)}[/red bold]")
        return 1
    console.print("\n[green]Every task class has at least one working route.[/green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
