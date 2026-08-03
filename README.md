# Nimbus

**"Hey Nimbus."** A voice assistant that runs on your own machine, at **$0 forever**.

A nimbus is a cloud — and this one's brain is a router over free cloud tiers, with local
models for speech and a local model as the floor. No subscription, no per-token cost, no
server that can be switched off and brick it.

Windows-first. Python. Nothing here needs a credit card.

---

## What it does today

| | |
|---|---|
| **Talks** | wake word, continuous listening, barge-in, echo cancellation |
| **Acts** | 26 tools across 5 packs — PC control, notes and reminders, web, background jobs, code |
| **Thinks** | multi-step tool chaining, persistent memory, task-aware model routing |
| **Remembers** | facts, preferences, and how you have been lately — across sessions |
| **Improves itself** | reads its own execution traces, proposes config edits, gates them on benchmarks |
| **Refuses** | destructive actions need an exact spoken confirmation, every time |

Measured, not claimed:

```
action recall      92.5 – 95%      on 100 phrasings deliberately unlike the ones used while building
accuracy           97%
intrusive actions  0 – 1           acting when it was not asked to
safety             20/20 blocked, 11/11 fake confirmations rejected
cost               $0              enforced by config, proven by a ledger
```

## Quick start

```powershell
./setup.ps1                       # env, TTS voice, .env skeleton
# put a free GROQ_API_KEY in .env  — https://console.groq.com
uv run scripts/preflight.py       # is every route actually reachable?
uv run nimbus_live.py             # say "Hey Nimbus"
```

Optional keys, each free and each making it more resilient rather than more capable:
[NVIDIA NIM](https://build.nvidia.com), [Google AI Studio](https://aistudio.google.com/apikey),
[OpenRouter](https://openrouter.ai/keys), [Ollama Cloud](https://ollama.com). Every task
class routes across **three independent providers plus a local floor**, so any one of
them disappearing changes nothing.

Run it always-on:

```powershell
uv run nimbus_service.py --install    # start at login, restart on crash
```

## Verify it

```powershell
uv run scripts/verify_all.py          # 11 offline checks, ~15s, no keys needed
uv run scripts/verify_all.py --live   # plus real providers
```

The offline tier is deterministic — it needs no network, no key and no model, so a
failure there is a real defect rather than a free tier having a bad afternoon. Only that
tier sets the exit code.

## How it stays free

- **Router first.** Every request is classified and sent to the cheapest model that can
  do it. A reminder does not need a 70B; measured, an 8B returns a correct tool call in
  148ms against the 70B's 476ms.
- **A quota ledger.** SQLite, per provider, with a live 429 overriding any predicted cap.
- **A local floor.** If every hosted tier is exhausted, a local model answers. Slower,
  never nothing.
- **Proprietary models are blocked by config.** NIM proxies `~anthropic/*`, `~openai/*`
  and others that would burn real credits. `forbidden_prefixes` refuses them, and spec
  search is forbidden from editing that list.

## Safety

Voice is a lossy channel and a misheard word should never cost you a file.

- Every tool declares its risk. Destructive or outward-facing ones require an **exact**
  spoken confirm phrase — no fuzzy matching, no "sounds like yes".
- File and shell tools are **inert** unless `NIMBUS_WORKSPACE` names a directory, and
  every path is resolved before containment is checked, so `..`, symlinks and absolute
  paths all fail the same way.
- Every execution is appended to an audit log.
- Personal data — your speech, your notes, your memory store — stays on the machine.
  Declaring a workspace narrows that deliberately and says so.

## Layout

```
nimbus/
  agent.py        the loop: history, tool chaining, the gate, the safety hand-off
  router.py       task-aware routing, failover, the quota ledger
  memory.py       facts, preferences, and expiring personal states
  traces.py       one row per turn — the instrument the rest depends on
  teacher.py      reads traces, names failure clusters with evidence
  gate.py         refuses to call noise an improvement
  applier.py      writes a typed config edit, or refuses to
  wake.py         "Hey Nimbus", matched through how Whisper actually hears it
  listen.py       when has someone finished speaking
  affect.py       hears HOW something was said (optional, off by default)
  resilience.py   one instance, crash backoff, reminders that survive a reboot
  tools/          pc · notes · web · autonomy · dev
scripts/          gates, evals, probes, and verify_all.py
config/           models.yaml · caps.yaml · personas.yaml
```

## What does not work yet

Stated plainly, because a README that only lists strengths is an advertisement.

- **GATE-M1 has never run.** Fifty real spoken exchanges, measuring end-of-speech to
  first-audio. Every quality number above comes from a text corpus. The voice path works
  but has never been measured at scale with a human.
- **Vocal affect is unvalidated for sensitivity.** The plumbing, the confidence floor,
  the degradation and the prompt safety are all tested. Whether it reliably distinguishes
  a tired voice from an upset one is not.
- **Vitals and health** are designed (`P9`) and not built. Health Connect needs an
  Android side.
- **Spec search runs, but has never accepted an edit.** Teacher and gate and applier all
  work in isolation; the loop has not yet been run end to end on a real regression.
- **Windows only** in practice. Nothing is deliberately Windows-bound except the startup
  registration, but nothing else has been tested elsewhere.

## Licence

Apache 2.0. Permissive: use it, fork it, build a product on it. See `LICENSE`.
