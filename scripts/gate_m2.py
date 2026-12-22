"""GATE-M2 — pull a provider's key mid-conversation. Does Nimbus keep working?

The gate from P2, never actually run: "pull a provider's key mid-conversation - Nimbus
reroutes, keeps working, and says so."

It matters more than it sounds. The entire $0 thesis rests on free tiers, and free tiers
are exactly the things that vanish without notice. A router that fails over on paper and
not in practice is worth nothing, and the only way to know which one this is, is to take
a key away while it is talking.

Four scenarios, each a real way this breaks:

  1. PRIMARY KEY REMOVED        the top provider's key disappears mid-conversation
  2. WHOLE FAST TIER REMOVED    every hosted key gone; only local remains
  3. RATE LIMITED               a live 429 marks a model exhausted (the common case)
  4. EVERYTHING GONE            no provider at all - it must say so, not crash

Run:  uv run scripts/gate_m2.py
      uv run scripts/gate_m2.py --keep-local     skip scenario 4
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nimbus.agent import Agent, load_persona  # noqa: E402
from nimbus.router import KEY_VARS, NoProviderAvailable  # noqa: E402

console = Console()

# Deliberately ordinary. The gate is about the router, so the utterances must not be
# the interesting variable.
TURNS = ["what time is it", "what's the weather in Bengaluru", "what day is it"]


class Keys:
    """Remove and restore API keys, always restoring even on a crash."""

    def __init__(self) -> None:
        self.saved: dict[str, str] = {}

    def drop(self, *providers: str) -> list[str]:
        gone = []
        for p in providers:
            var = KEY_VARS.get(p)
            if var and os.environ.get(var):
                self.saved[var] = os.environ.pop(var)
                gone.append(p)
        return gone

    def restore(self) -> None:
        for var, val in self.saved.items():
            os.environ[var] = val
        self.saved.clear()


def run_turns(agent: Agent, n: int = 2) -> list[dict]:
    out = []
    for text in TURNS[:n]:
        agent.history.clear()
        t0 = time.perf_counter()
        try:
            r = agent.turn(text)
            out.append({
                "said": text, "ok": bool(r.text),
                "served": f"{r.choice.provider}/{r.choice.model}" if r.choice else "-",
                "reply": (r.text or "")[:70],
                "ms": (time.perf_counter() - t0) * 1000,
                "error": "",
            })
        except NoProviderAvailable as e:
            out.append({"said": text, "ok": False, "served": "-", "reply": "",
                        "ms": (time.perf_counter() - t0) * 1000,
                        "error": f"NoProviderAvailable: {e}"})
        except Exception as e:  # noqa: BLE001
            # An unexpected exception in a failover drill is the finding, so print the
            # traceback rather than a one-line summary. A drill that hides where it
            # broke is a drill that has to be run twice.
            import traceback

            console.print(f"[red]unexpected {type(e).__name__} on {text!r}[/red]")
            console.print("[dim]" + "".join(
                traceback.format_exception(type(e), e, e.__traceback__)[-6:]) + "[/dim]")
            out.append({"said": text, "ok": False, "served": "-", "reply": "",
                        "ms": (time.perf_counter() - t0) * 1000,
                        "error": f"{type(e).__name__}: {e}"})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-local", action="store_true",
                    help="skip the no-provider-at-all scenario")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)

    # Traces off: this is a fault-injection drill, not conversation to learn from.
    os.environ["NIMBUS_TRACE"] = "0"

    prompt, _ = load_persona("cloud")
    agent = Agent(system=prompt, use_memory=False)
    keys = Keys()
    findings: list[tuple[str, bool, str]] = []

    console.print("[bold]GATE-M2 — failover under key loss[/bold]\n")
    t = Table()
    for c in ("scenario", "utterance", "served by", "ms", "result"):
        t.add_column(c, overflow="fold", justify="right" if c == "ms" else "left")

    try:
        # ---- baseline ----------------------------------------------------
        base = run_turns(agent, 2)
        for r in base:
            t.add_row("0. all keys present", r["said"], r["served"], f"{r['ms']:,.0f}",
                      "[green]ok[/green]" if r["ok"] else f"[red]{r['error']}[/red]")
        findings.append(("baseline works", all(r["ok"] for r in base),
                         f"{sum(r['ok'] for r in base)}/{len(base)} turns answered"))
        first_provider = base[0]["served"].split("/")[0] if base else ""

        # ---- 1. primary provider's key removed ---------------------------
        gone = keys.drop(first_provider) if first_provider else []
        after = run_turns(agent, 2)
        for r in after:
            t.add_row(f"1. {first_provider} key pulled", r["said"], r["served"],
                      f"{r['ms']:,.0f}",
                      "[green]rerouted[/green]" if r["ok"] else f"[red]{r['error']}[/red]")
        moved = all(r["ok"] for r in after) and all(
            not r["served"].startswith(first_provider) for r in after)
        findings.append((f"reroutes when {first_provider or 'primary'} disappears",
                         moved, f"now served by {after[0]['served'] if after else '-'}"))

        # ---- 2. every hosted key removed ---------------------------------
        keys.drop(*[p for p in KEY_VARS if p not in ("ollama_local",)])
        local = run_turns(agent, 1)
        for r in local:
            t.add_row("2. all hosted keys pulled", r["said"], r["served"],
                      f"{r['ms']:,.0f}",
                      "[green]local floor held[/green]" if r["ok"]
                      else f"[red]{r['error']}[/red]")
        findings.append(("falls through to the local floor",
                         all(r["ok"] for r in local),
                         local[0]["served"] if local else "-"))
        keys.restore()

        # ---- 3. a live 429 marks a model exhausted ------------------------
        chain = agent.router.models["routes"]["chat"]
        top = chain[0]
        agent.router.ledger.mark_exhausted(top["provider"], top["model"],
                                           retry_after_s=120, reason="GATE-M2 drill")
        rl = run_turns(agent, 1)
        for r in rl:
            t.add_row(f"3. 429 on {top['model'][:22]}", r["said"], r["served"],
                      f"{r['ms']:,.0f}",
                      "[green]skipped it[/green]" if r["ok"] else f"[red]{r['error']}[/red]")
        skipped = bool(rl) and rl[0]["ok"] and not rl[0]["served"].endswith(top["model"])
        findings.append(("honours a live 429 and skips that model", skipped,
                         rl[0]["served"] if rl else "-"))
        agent.router.ledger.db.execute(
            "DELETE FROM exhausted WHERE provider=? AND model=?",
            (top["provider"], top["model"]))
        agent.router.ledger.db.commit()

        # ---- 4. nothing at all -------------------------------------------
        if not args.keep_local:
            keys.drop(*KEY_VARS.keys())
            saved_local = agent.router.models["tiers"].get("local", [])
            agent.router.models["tiers"]["local"] = []
            saved_routes = agent.router.models["routes"]
            agent.router.models["routes"] = {k: [] for k in saved_routes}
            none = run_turns(agent, 1)
            for r in none:
                # Saying so IS the pass. Crashing, or silently doing nothing, is not.
                spoke = bool(r["reply"]) or "NoProviderAvailable" in r["error"]
                t.add_row("4. no provider at all", r["said"], "-", f"{r['ms']:,.0f}",
                          "[green]said so, no crash[/green]" if spoke
                          else f"[red]{r['error']}[/red]")
            findings.append(("says so when nothing is reachable, without crashing",
                             all(bool(r["reply"]) or "NoProviderAvailable" in r["error"]
                                 for r in none),
                             (none[0]["reply"] or none[0]["error"])[:60] if none else "-"))
            agent.router.models["routes"] = saved_routes
            agent.router.models["tiers"]["local"] = saved_local
            keys.restore()

    finally:
        keys.restore()

    console.print(t)

    console.print("\n[bold]GATE-M2 findings[/bold]")
    for name, ok, detail in findings:
        console.print(f"  {'[green]PASS[/green]' if ok else '[red]FAIL[/red]'}  "
                      f"{name}   [dim]{detail}[/dim]")

    failed = [f for f in findings if not f[1]]
    console.print(f"\n[bold]{'GATE-M2 PASS' if not failed else 'GATE-M2 FAIL'}[/bold] "
                  f"— {len(findings) - len(failed)}/{len(findings)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
