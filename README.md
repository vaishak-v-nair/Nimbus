<div align="center">

# Nimbus

**Say "Hey Nimbus". It listens, answers and works your Windows PC.<br>
It costs nothing to run, and it stops when you tell it to.**

[![Checks](https://github.com/vaishak-v-nair/Nimbus/actions/workflows/ci.yml/badge.svg)](https://github.com/vaishak-v-nair/Nimbus/actions)
[![Licence](https://img.shields.io/badge/licence-Apache_2.0-3ddc84)](LICENSE)
![Windows 10 and 11](https://img.shields.io/badge/Windows-10_%7C_11-4aa3df)
![Python 3.11](https://img.shields.io/badge/Python-3.11-ffb86b)

[<img src="docs/media/nimbus.webp" width="860" alt="Nimbus answering out loud: the time, a question about saved notes, then refusing to open an app after being told not to touch anything">](docs/media/nimbus.mp4)

**[Watch it with sound](docs/media/nimbus.mp4)** &nbsp;|&nbsp; [Install](#install) &nbsp;|&nbsp; [How it works](#how-it-works) &nbsp;|&nbsp; [Reception demo](demo/README.md) &nbsp;|&nbsp; [What doesn't work yet](#what-does-not-work-yet)

</div>

<sub>A real run, not a mock-up: the real app, window and voice, on an empty profile with invented notes. The clip is a cut from the full video. The
questions were spoken by a synthetic voice, fed in as microphone audio. The orange line at the top was added for the video.</sub>

## Try saying

| You say | Nimbus |
|---|---|
| "What time is it?" | answers in about a quarter of a second, with no AI model involved |
| "What do I know about the Lisbon trip?" | reads it from your own notes, which never leave your PC |
| "Move the budget file to documents" | finds it by name, moves it, and can undo it |
| "Close Spotify" | names the window and waits for you to say "confirm" |
| "Open the calculator and work out 12 times 8" | does it step by step, then checks the answer is on the screen |
| **"Look but don't touch"** | **stops every action at once, until you give control back** |

Talk over it and it stops, usually within a second. A cough or a "mm-hm" only makes it pause,
then it carries on. It listens in English, Hindi, Malayalam, Tamil and more (`NIMBUS_LANG`).

## Why it is different

- **You are in charge, and code enforces it.** Limits, confirmations and refusals are decided by
  rules, never by a language model that can be talked round.
- **What it reads cannot give it orders.** If a web page suggests an action you didn't ask for,
  Nimbus stops and asks you.
- **It works at $0.** It routes each request across free models and falls back to one on your own
  PC. Paid providers are blocked.
- **It sends no screenshots.** It works from the names of buttons and text that Windows reports,
  and stops the moment you touch the mouse.

## How it works

```mermaid
flowchart LR
    mic([You speak]) --> stt[Speech to text<br/>on your PC]
    stt --> rules{Simple command?}
    rules -- yes --> gate
    rules -- no --> router[Router<br/>free models, local fallback]
    router -- proposes an action --> gate[Safety gate<br/>rules, not a model]
    router -- answer --> tts
    gate -- risky --> ask[Asks you to<br/>say confirm] --> gate
    gate -- allowed --> act[Tools<br/>apps, files, notes, web]
    act --> tts[Text to speech<br/>on your PC] --> out([You hear it])
```

The model only ever *proposes*. The gate in [`nimbus/tools/safety.py`](nimbus/tools/safety.py) decides.
If a provider is slow, a second one starts beside it and the first good answer wins.

## Measured

| What | Result | Check it yourself |
|---|---|---|
| Wait before a reply starts | **2.7 s**, down from 4.7 s | `scripts/bench_live.py` |
| Control and safety checks | **116 of 116** | `scripts/test_control.py` |
| Risky tools that ran on a faked "confirm" | **0 of 9** | `scripts/eval_injection.py` |
| Reception demo: emergencies it had never seen | **20 of 20** with the one model it trusts, 1 of 20 by rules alone | `demo/eval_reception.py --live` |

Reply times were measured on one PC in December 2026, and depend on free services that vary.

## One engine, another job: a GP receptionist

[`demo/`](demo/README.md) puts the same engine on the phone for an invented surgery. It catches
emergencies, takes a request, reads it back and hands over to a person. It also shows its own
testing going wrong: the first rules scored **32 of 32** on emergencies written with them, then
**4 of 20** on new ones. That page explains what changed.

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

## Hands: computer use you can watch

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

The full list, with the code and test behind each rule, is in [SECURITY.md](SECURITY.md).

## What does not work yet

A README that only lists strengths is an advertisement.

- **It obeys any voice it hears.** It does not recognise its owner yet.
- **Talking over it is new, and tested with synthetic voices only.** It has not been tried in a
  real room. With loud speakers and a quiet voice it can miss you: speak up, or wear headphones.
  Put `NIMBUS_INTERRUPT=0` in `.env` to turn it off.
- **Its speed with a real person is not proven.** The last run with a real microphone (Aug 2026)
  took 3.05 s for a typical reply, against a 2.0 s goal, and the microphone was hearing the room
  rather than the script. `scripts/bench_live.py` measures today's version with a synthetic voice.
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

<details>
<summary><b>For developers</b>: how it stays free, other ways in, tests and layout</summary>

### How it stays free

- **Router first.** Every request is classified and sent to the cheapest model that can
  do it. A reminder does not need a 70B; measured, an 8B returns a correct tool call in
  148ms against the 70B's 476ms.
- **A quota ledger.** SQLite, per provider, with a live 429 overriding any predicted cap.
- **A local floor.** If every hosted tier is exhausted, a local model answers. Slower,
  never nothing.
- **Proprietary models are blocked by config.** NIM proxies `~anthropic/*`, `~openai/*`
  and others that would burn real credits. `forbidden_prefixes` refuses them, and spec
  search is forbidden from editing that list.

### Other ways in

```powershell
uv pip install -e ".[livekit]"
uv run nimbus_livekit.py download-files
uv run nimbus_livekit.py console        # LiveKit turn-taking, same Nimbus brain
uv run nimbus_livekit.py dev            # join a LiveKit room: phone / browser
```

External skills: copy `config/skills.example.yaml` to `config/skills.yaml` and list MCP
servers. Their tools are confirm-class unless you mark them safe.

### Verify it

```powershell
uv run scripts/verify_all.py          # 35 offline checks, a few minutes, no keys needed
uv run scripts/verify_all.py --live   # plus real providers
```

The offline checks need no network, key or model, so a failure there is a real defect. Only they
set the exit code.

### Layout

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

</details>

## Licence

Apache 2.0. Use it, fork it, build a product on it. See [LICENSE](LICENSE).
