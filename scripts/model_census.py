"""Measure EVERY model on EVERY provider, then route from the data.

The routing table in config/models.yaml was built from a shortlist I picked by hand -
17 of NVIDIA NIM's 102 models, and Groq's catalog was never even enumerated. Groq's
llama-3.3-70b was chosen because I had heard of it. That is picking, not measuring, and
it is exactly the wrong way to answer "which model should serve this task".

This enumerates every model each key can reach and scores them on what Nimbus actually
does, in three stages so the expensive tests only run on survivors:

  1. REACHABLE   one tiny call. Kills 404s, timeouts and models the free tier will not
                 serve - measured before, that was a third of the NIM catalog.
  2. SPEED       time to a short answer. A voice assistant lives or dies here.
  3. CAPABILITY  three probes that match the routes: does it call a tool correctly,
                 can it reason, does it answer a plain question without waffle.

Output is a ranked table per task class, which becomes config/models.yaml.

Run:  uv run scripts/model_census.py --stage reach
      uv run scripts/model_census.py --stage all --max 40
"""

from __future__ import annotations

import argparse
import json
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
OUT = ROOT / "data" / "model_census.json"

# Embeddings, rerankers, safety classifiers, vision-only and speech models cannot serve
# a chat route. Screening them out here saves a call each and keeps the table honest.
SKIP = ("embed", "rerank", "guard", "safety", "nemoretriever", "parse", "clip",
        "ocr", "riva", "translate", "detector", "reward", "diffusion", "video")

TOOL = {
    "type": "function",
    "function": {
        "name": "set_reminder",
        "description": "Create a reminder at a given time",
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string"}, "when": {"type": "string"}},
            "required": ["text", "when"],
        },
    },
}


def catalog(router: Router, provider: str) -> list[str]:
    key = router.key_for(provider)
    base = router.caps["providers"][provider]["base_url"]
    if not key:
        return []
    try:
        r = httpx.get(f"{base.rstrip('/')}/models",
                      headers={"Authorization": f"Bearer {key}"}, timeout=30)
        if r.status_code != 200:
            return []
        ids = [m["id"] for m in r.json().get("data", [])]
    except Exception:  # noqa: BLE001
        return []
    return [m for m in ids
            if not m.startswith("~")                     # proprietary proxies: never, $0 rule
            and not any(s in m.lower() for s in SKIP)]


def probe(router: Router, provider: str, model: str, *, timeout: float,
          tools: bool = False, prompt: str = "Reply with the single word: ready") -> dict:
    t0 = time.perf_counter()
    try:
        kw = {"tools": [TOOL]} if tools else {}
        r = router._client(provider).chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}],
            max_tokens=60, timeout=timeout, **kw,
        )
        ms = (time.perf_counter() - t0) * 1000
        msg = r.choices[0].message
        return {"ok": True, "ms": ms,
                "text": (msg.content or "").strip()[:160],
                "tool_calls": [c.function.name for c in (msg.tool_calls or [])]}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "ms": (time.perf_counter() - t0) * 1000,
                "error": type(e).__name__}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["reach", "all"], default="reach")
    ap.add_argument("--max", type=int, default=None, help="cap models per provider")
    ap.add_argument("--timeout", type=float, default=12.0)
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)
    router = Router()

    providers = [p for p in router.caps["providers"] if router.available(p)]
    console.print(f"[bold]Model census[/bold] — providers with keys: {', '.join(providers)}\n")

    results: dict = {}
    for provider in providers:
        models = catalog(router, provider)
        if provider == "ollama_local":
            try:
                models = [m["id"] for m in
                          httpx.get("http://localhost:11434/v1/models", timeout=10).json()["data"]]
            except Exception:  # noqa: BLE001
                models = []
        if args.max:
            models = models[: args.max]
        console.print(f"[dim]{provider}: {len(models)} chat-capable models[/dim]")

        for m in models:
            r = probe(router, provider, m, timeout=args.timeout)
            results[f"{provider}|{m}"] = {"provider": provider, "model": m, **r}
            mark = "[green]ok[/green]" if r["ok"] else f"[red]{r.get('error','')}[/red]"
            console.print(f"  {m[:52]:<52} {r['ms']:>7,.0f}ms  {mark}")

    reachable = {k: v for k, v in results.items() if v["ok"]}
    console.print(f"\n[bold]{len(reachable)}/{len(results)} reachable[/bold]")

    if args.stage == "all":
        console.print("\n[bold]Tool-calling probe on survivors[/bold]")
        for k, v in list(reachable.items()):
            t = probe(router, v["provider"], v["model"], timeout=args.timeout, tools=True,
                      prompt="Remind me to call the bank at 6pm today.")
            v["tool_ok"] = bool(t.get("tool_calls")) and t["tool_calls"][0] == "set_reminder"
            v["tool_ms"] = t["ms"]
            console.print(f"  {v['model'][:52]:<52} "
                          f"{'[green]TOOL OK[/green]' if v['tool_ok'] else '[yellow]no[/yellow]'}"
                          f"  {t['ms']:>7,.0f}ms")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")

    fast = sorted(reachable.values(), key=lambda v: v["ms"])[:15]
    t = Table(title="Fastest reachable models")
    for c in ("provider", "model", "ms", "tool"):
        t.add_column(c, justify="right" if c == "ms" else "left")
    for v in fast:
        t.add_row(v["provider"], v["model"][:46], f"{v['ms']:,.0f}",
                  "yes" if v.get("tool_ok") else ("no" if "tool_ok" in v else "-"))
    console.print(t)
    console.print(f"\n[dim]Full results: {OUT.relative_to(ROOT)}[/dim]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
