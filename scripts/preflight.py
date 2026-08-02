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


def installed_locally() -> tuple[bool, set[str]]:
    """(daemon_up, models_it_serves) - and the two must not be collapsed.

    The first version returned a bare set, so "the daemon is not running" and "the
    daemon is running but empty" both came out as the empty set. Preflight then told
    Vaishak to run `ollama pull qwen2.5:3b` when the model was already on disk and the
    SERVICE was down. A wrong fix is worse than no fix: it sends you to re-download two
    gigabytes to solve a problem that needed the app started.

    Distinguishing the two is the whole job of a diagnostic.
    """
    try:
        r = httpx.get("http://localhost:11434/api/tags", timeout=10)
        return True, {m["name"] for m in r.json().get("models", [])}
    except Exception:  # noqa: BLE001
        return False, set()


def check(router: Router, provider: str, model: str, repeat: int) -> tuple[bool, float, str]:
    """Median of N calls, not one.

    The first version took a single sample and reported whatever it got. On another
    machine that made ollama_cloud/gemma4:31b look like a 17,773ms model; five calls
    put its median at 772ms. The 17s was a cold start, and I had already ordered the
    routing table off single samples exactly like that one.

    Median rather than mean, because the cold start is a real outlier that should not
    drag the estimate but should not be hidden either - it is reported separately.
    """
    samples: list[float] = []
    err = ""
    for _ in range(repeat):
        t0 = time.perf_counter()
        try:
            router._client(provider).chat.completions.create(
                model=model, max_tokens=4, timeout=25,
                messages=[{"role": "user", "content": "say: ok"}],
            )
            samples.append((time.perf_counter() - t0) * 1000)
        except Exception as e:  # noqa: BLE001
            err = str(e)[:52]
    if not samples:
        return False, 0.0, err
    samples.sort()
    return True, samples[len(samples) // 2], err


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3,
                    help="samples per model; the median is reported (default 3)")
    repeat = max(1, ap.parse_args().repeat)

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)
    router = Router()

    daemon_up, local_models = installed_locally()
    local_providers = router.models.get("tiers", {}).get("local", [])

    console.print("[bold]Preflight[/bold] — checking that the routing table is true\n")

    # The local floor first, because it is the one that failed silently and the one
    # every other chain ends in. A missing local model is not a degraded mode, it is
    # the removal of the only tier that is guaranteed free and offline.
    for p in local_providers:
        pinned = router.caps["providers"][p].get("pinned_model", "")
        if not daemon_up:
            # Say which failure it is, and check the disk before recommending a download.
            on_disk = (Path.home() / ".ollama/models/manifests/registry.ollama.ai/library"
                       / pinned.split(":")[0] / (pinned.split(":") + ["latest"])[1]).exists()
            console.print(f"[red]LOCAL FLOOR DOWN[/red] — the Ollama service is not "
                          f"running (nothing listening on 11434).")
            console.print(f"[dim]  the model is {'already on disk' if on_disk else 'NOT on disk'}"
                          f" — this is a service problem, not a download problem[/dim]")
            console.print(f"[dim]  fix: start Ollama, then "
                          f"{'nothing else' if on_disk else f'ollama pull {pinned}'}[/dim]\n")
        elif pinned and pinned not in local_models:
            console.print(f"[red]LOCAL FLOOR MISSING[/red] — {p} is up but '{pinned}' "
                          f"is not installed. Has: {', '.join(sorted(local_models)) or '(none)'}")
            console.print(f"[dim]  fix: ollama pull {pinned}[/dim]\n")
        else:
            console.print(f"[green]local floor ok[/green] — {p}/{pinned}\n")

    seen: dict[tuple[str, str], tuple[bool, float, str]] = {}
    broken: list[str] = []
    slow: list[str] = []
    targets = router.models.get("latency_targets_s", {})

    t = Table(title=f"Routes (median of {repeat})")
    for c in ("task", "provider/model", "ms", "budget", "status"):
        t.add_column(c, justify="right" if c in ("ms", "budget") else "left")

    for task, chain in router.models.get("routes", {}).items():
        usable = 0
        for i, entry in enumerate(chain):
            p, m = entry["provider"], entry["model"]
            if not router.available(p):
                t.add_row(task if i == 0 else "", f"{p}/{m}"[:44], "-", "-",
                          "[dim]no key[/dim]")
                continue
            if (p, m) not in seen:
                seen[(p, m)] = check(router, p, m, repeat)
            ok, ms, err = seen[(p, m)]

            # A reachable model that misses the latency budget is NOT "ok". The first
            # version of this script reported a 17,773ms response as ok, which is true
            # about HTTP and false about the product - nobody waits eighteen seconds to
            # hear what the weather is. Reachability and fitness are different questions
            # and conflating them is how a slow route survives a green check.
            budget_s = targets.get(router.tier_of(p), 0)
            budget_ms = budget_s * 1000
            if not ok:
                status = f"[red]{err}[/red]"
            elif budget_ms and ms > budget_ms:
                status = f"[yellow]SLOW[/yellow]"
                slow.append(f"{task}: {p}/{m} {ms:,.0f}ms > {budget_s}s")
                usable += 1
            else:
                status = "[green]ok[/green]"
                usable += 1
            if ok and err:
                status += " [dim](flaky)[/dim]"

            t.add_row(task if i == 0 else "", f"{p}/{m}"[:44], f"{ms:,.0f}",
                      f"{budget_s:g}s" if budget_s else "-", status)
        if usable == 0:
            broken.append(task)
        t.add_section()

    console.print(t)

    if slow:
        console.print("\n[yellow bold]Reachable but over budget:[/yellow bold]")
        for s in slow:
            console.print(f"  {s}")
        console.print("[dim]Cold starts inflate a first call - ollama_cloud unloads idle "
                      "models, so a rarely-used failover leg is always cold.[/dim]")

    if broken:
        console.print(f"\n[red bold]{len(broken)} task class(es) have NO working route: "
                      f"{', '.join(broken)}[/red bold]")
        return 1
    console.print("\n[green]Every task class has at least one working route.[/green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
