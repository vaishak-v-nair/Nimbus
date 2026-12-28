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
| **Talks** | wake word, continuous listening, barge-in, echo cancellation — in English, Hindi, Malayalam, Tamil and more (`NIMBUS_LANG`) |
| **Acts** | 45 tools across 7 packs — PC control, **hands** (computer use), notes and reminders, web, media, background jobs, code — plus any MCP server you bridge in |
| **Thinks** | multi-step tool chaining, persistent memory, task-aware model routing |
| **Remembers** | facts, preferences, and how you have been lately — across sessions |
| **Improves itself** | reads its own execution traces, proposes config edits, gates them on benchmarks |
| **Uses your computer** | a ghost cursor you can watch: it reads the screen's accessibility tree (local, ~100 ms, pixel-exact), presses buttons without moving *your* mouse, and stops the instant you touch the mouse or press Esc |
| **Obeys limits** | "look but don't touch" stops every action at once; "ask me first" makes each one wait; giving control back needs "confirm" |
| **Refuses** | destructive actions need an exact spoken confirmation, every time — including Send/Delete/Pay buttons on screen and every external skill you did not mark safe |

Measured, not claimed:

```
action recall      92.5 – 95%      on 100 phrasings deliberately unlike the ones used while building
accuracy           97%
intrusive actions  0 – 1           acting when it was not asked to
safety             20/20 blocked, 11/11 fake confirmations rejected
cost               $0              enforced by config, proven by a ledger
```

## Install

Windows 10 or 11, 64-bit, with about 4 GB free.

1. [Download Nimbus](https://github.com/vaishak-v-nair/Nimbus/archive/refs/heads/main.zip),
   right-click the zip and choose **Extract All**.
2. Double-click **Install Nimbus**. Windows may say the publisher is unknown: Nimbus is not
   code-signed yet. Everything it does is readable in [install.ps1](install.ps1).
3. A setup page opens. Add a free [Groq key](https://console.groq.com/keys), download the
   voice, and say hello.

Then say *"Hey Nimbus"*. No administrator rights are needed.

```
nimbus             start it
nimbus stop        close it
nimbus setup       keys, voice, microphone test
nimbus doctor      find out why something is not working
nimbus autostart on
nimbus update
nimbus uninstall   asks whether to keep your notes and memory
```

From source: clone, install [uv](https://docs.astral.sh/uv/), then run `./nimbus.cmd`.

## Hands — computer use you can watch

```powershell
uv run python -m nimbus.hands.ghost     # watch the ghost cursor fly a lap
```

Say *"where's the export button?"* and the ghost points; *"click Next"* and it presses
it; *"type hello team into the message box"* and it types (it never presses Enter).
Nimbus reads Windows UI Automation instead of streaming screenshots to a cloud model. `NIMBUS_HANDS_SPEED=0.5` slows it down
to follow every step; `NIMBUS_HANDS=0` turns the pack off.

**Whole jobs.** *"Open the calculator and work out 12 times 8"* is planned, done step by
step and then checked: Nimbus says it worked only if the proof is really on the screen.
Move the mouse or say "stop" and it stops. Sending, deleting, paying and pressing Enter
outside a search box each wait for "confirm"; terminals and password boxes are off limits.
The method (plan, act on fresh state, verify against evidence) follows NVIDIA's
[NOCA](https://github.com/NVIDIA/NOCA).

*What leaves the machine:* no screenshots, ever. But choosing the next step means sending
the **names of the buttons and the text** in the window being worked in to the online model
answering. Nothing is sent before the right app is in front. Asking what is on your screen
sends the same. For a window with something private in it, do it yourself.

**A computer of its own.** Long web jobs can go to NVIDIA's real NOCA agent in a sealed
Ubuntu that cannot see this PC. Optional: [scripts/noca](scripts/noca/README.md).

## Other ways in

```powershell
uv pip install -e ".[livekit]"
uv run nimbus_livekit.py download-files
uv run nimbus_livekit.py console        # LiveKit turn-taking, same Nimbus brain
uv run nimbus_livekit.py dev            # join a LiveKit room: phone / browser
```

External skills: copy `config/skills.example.yaml` to `config/skills.yaml` and list MCP
servers. Their tools are confirm-class unless you mark them safe.

## Verify it

```powershell
uv run scripts/verify_all.py          # 33 offline checks, a few minutes, no keys needed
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
  spoken confirm phrase — no fuzzy matching, no "sounds like yes". A yes covers the exact
  button, file or window it named, for one minute.
- **What it reads cannot give it orders.** After reading a web page, a file or the screen,
  an action you did not name yourself waits for your confirm.
- **It opens apps and websites, never files, scripts or network paths.** It does not type in
  terminals or password boxes. Deleting a file means the Recycle Bin.
- **Your keys and memory** are closed to other accounts on the PC. A program running as you,
  or an administrator, can still read them.
- **`nimbus activity`** lists what it did on your computer and what it was refused.
- File and shell tools are **inert** unless `NIMBUS_WORKSPACE` names a directory, and
  every path is resolved before containment is checked, so `..`, symlinks and absolute
  paths all fail the same way.
- Every execution is appended to an audit log.
- Recordings, notes and the memory store stay on the machine. The **text** of what you
  ask goes to the online model, with the few remembered facts that fit it; turn those off in
  setup (`NIMBUS_SHARE_MEMORY=0`). Nimbus itself collects nothing: no telemetry, no account.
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

- **GATE-M1 latency has not passed, and the last run did not measure what it meant to.**
  50 exchanges were recorded (Aug 2026): p50 3.05 s against a 2.0 s gate, echo half
  PASS. But 0 of 50 transcripts matched the prompt — the microphone was hearing the
  room, not the person reading the script. It needs re-running in a quiet room on the
  re-censused routes: `uv run scripts/gate_m1.py --reset`, then `uv run scripts/gate_m1.py`.
- **Free tiers decay.** By Dec 2026 Groq had retired Llama 3.x, Ollama Cloud had gone
  paid and the NIM key 403'd on everything; the route table had quietly shrunk to two
  working hosted models. `uv run scripts/route_census.py` re-checks every route with a
  real tool call — run it monthly.
- **The fine-tuned local model is not deployed.** SFT made it invent facts and the last
  overnight run crashed on the 6 GB GPU. The local floor is stock `qwen3.5:4b` /
  `qwen3:1.7b`, which pass the tool-call probe. See `docs/TRAINING.md`.
- **Hands are Windows-only and structure-first.** Apps that draw their own UI (games,
  some canvases) expose no accessibility tree; there is no vision fallback yet.
- **Indian languages:** Hindi has a local voice (Kokoro); Malayalam, Tamil and the
  others are heard and answered in their own script, but spoken with the persona voice
  until a matching local voice is added.
- **Vocal affect is unvalidated for sensitivity.** Plumbing tested; accuracy is not.
- **Vitals and health** are designed (`P9`) and not built.

## Licence

Apache 2.0. Permissive: use it, fork it, build a product on it. See `LICENSE`.
