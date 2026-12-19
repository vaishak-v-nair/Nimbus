"""Route census — a REAL tool call against every candidate, timed, in one table.

Why this exists next to probe_models.py: on 2026-12-19 probe_models reported Gemini
3.5 as NOT FOUND while Google's own catalog listed it. Existence checks compare ids,
and ids get prefixed ("models/..."), aliased and renamed. The only check that cannot
lie is the one the assistant actually depends on: send a tool, get a tool call back.

Free tiers moved under us between August and December 2026 (Groq dropped Llama 3.x,
Ollama Cloud went paid, NIM started 403ing some models). Re-run this whenever routing
feels wrong; it is the burn-table's evidence, not an opinion.

Run:  uv run scripts/route_census.py                 every candidate below
      uv run scripts/route_census.py --json out.json write results for models.yaml
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=True)

PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "google_ai_studio": ("https://generativelanguage.googleapis.com/v1beta/openai",
                         "GOOGLE_AI_STUDIO_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_KEY"),
    "nvidia_nim": ("https://integrate.api.nvidia.com/v1", "NVIDIA_NIM_KEY"),
    "ollama_local": ("http://127.0.0.1:11434/v1", None),
}

CANDIDATES = {
    "groq": ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"],
    "google_ai_studio": ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash",
                         "gemini-flash-lite-latest", "gemma-4-31b-it",
                         "gemma-4-26b-a4b-it"],
    "openrouter": ["scaledown/toolcall-fast:free", "google/gemma-4-31b-it:free",
                   "nvidia/nemotron-3.5-lightning:free",
                   "nvidia/nemotron-3-ultra-550b-a55b:free", "z-ai/glm-5.3:free"],
    "nvidia_nim": ["nvidia/nemotron-3.5-lightning-30b-a3b", "qwen/qwen4-35b-a3b",
                   "z-ai/glm-5.3-flash", "nvidia/nemotron-3-ultra-550b-a55b",
                   "minimaxai/minimax-m3.1-flash", "moonshotai/kimi-k3.1-pro"],
    "ollama_local": ["qwen3:1.7b", "qwen3.5:4b", "qwen3.5:9b-q4_K_M", "qwen3-vl:2b"],
}

TOOL = {"type": "function", "function": {
    "name": "set_reminder", "description": "Create a reminder at a given time",
    "parameters": {"type": "object", "properties": {
        "text": {"type": "string"}, "when": {"type": "string"}},
        "required": ["text", "when"]}}}
MSG = [{"role": "user", "content": "remind me to call mum at 6pm"}]


def probe(provider: str, model: str) -> dict:
    base, keyvar = PROVIDERS[provider]
    key = os.environ.get(keyvar, "") if keyvar else "ollama"
    if keyvar and not key:
        return {"provider": provider, "model": model, "ok": False, "note": "no key"}
    body = {"model": model, "messages": MSG, "tools": [TOOL], "max_tokens": 200,
            "tool_choice": "auto"}
    t0 = time.perf_counter()
    try:
        r = httpx.post(f"{base}/chat/completions", json=body, timeout=45,
                       headers={"Authorization": f"Bearer {key}"})
        ms = round((time.perf_counter() - t0) * 1000)
        if r.status_code != 200:
            return {"provider": provider, "model": model, "ok": False, "ms": ms,
                    "note": f"HTTP {r.status_code} {r.text[:90]!r}"}
        msg = r.json()["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        ok = bool(calls) and calls[0]["function"]["name"] == "set_reminder"
        return {"provider": provider, "model": model, "ok": ok, "ms": ms,
                "note": "tool call" if ok else f"no tool call: {str(msg.get('content'))[:60]!r}"}
    except Exception as e:  # noqa: BLE001
        return {"provider": provider, "model": model, "ok": False,
                "ms": round((time.perf_counter() - t0) * 1000), "note": type(e).__name__}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    jobs = [(p, m) for p, ms in CANDIDATES.items() for m in ms]
    # Local models run one at a time (one GPU); hosted ones in parallel.
    hosted = [j for j in jobs if j[0] != "ollama_local"]
    local = [j for j in jobs if j[0] == "ollama_local"]
    with cf.ThreadPoolExecutor(8) as ex:
        results = list(ex.map(lambda j: probe(*j), hosted))
    results += [probe(*j) for j in local]
    results.sort(key=lambda r: (not r["ok"], r.get("ms", 1e9)))
    print(f"{'ok':3} {'ms':>6}  {'provider':17} {'model':42} note")
    for r in results:
        print(f"{'OK' if r['ok'] else '--':3} {r.get('ms', 0):>6}  {r['provider']:17} "
              f"{r['model']:42} {r['note']}")
    print(f"\n{sum(r['ok'] for r in results)}/{len(results)} candidates return a real tool call")
    if a.json:
        Path(a.json).write_text(json.dumps(
            {"as_of": time.strftime("%Y-%m-%d"), "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
