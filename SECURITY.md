# The rules Nimbus cannot break

Not aspirations. Each rule names the code that enforces it and the test that proves
the enforcement still works — `uv run scripts/verify_all.py` runs every one of them.
A rule without an enforcer is a wish; nothing on this list is a wish.

## 1. Money cannot move without two deliberate switches

A paid provider is selected only when BOTH are true: its key is present AND
`NIMBUS_ALLOW_PAID=1` is set. A stray `ANTHROPIC_API_KEY` sitting in `.env` for some
other project can never start billing on its own. `$0-forever` is the default state,
not a discipline.

- Enforced: `nimbus/router.py` (`PAID_PROVIDERS`, `key_for`), `config/caps.yaml`
- Proved: `scripts/test_paid_gate.py` — key without switch, switch without key,
  and the eligible-order check

## 2. Keys live in `.env` or the Credential Manager. Nowhere else. Ever.

Never in code, never in config committed to git, never in vault notes, never in
memory files, never spoken. `.env` is gitignored. Keys are the user's to place —
no tool or model writes credential material anywhere.

- Enforced: `.gitignore`, `nimbus/router.py` `KEY_VARS` (env-lookup only)
- Checked here: history scan for provider key prefixes across recent commits — the
  only match is a labeled fake in the paid-gate test

## 3. Recordings, notes and memory are stored only on this machine

The text of a request goes to the online model that answers it, with the few remembered
facts that fit it (`NIMBUS_SHARE_MEMORY=0` stops the facts). The stores themselves do not:
utterances, recordings, the trace database, memory, and notes are Class L:
`data/`, `recordings/`, `Nimbus Intelligence/` are gitignored and never published.
Results of `LOCAL_ONLY` tools (file contents, screenshots) are spoken directly and
never re-enter a hosted model's prompt. Third-party code stays in `quarantine/`
(gitignored) and never enters this repository's history.

- Enforced: `.gitignore`, `nimbus/agent.py` (`LOCAL_ONLY` short-stop)
- Proved: gitignore spot-checks; `scripts/test_dev_boundary.py`

## 4. Destructive or outward actions require exact spoken confirmation

Deletes, sends, and anything irreversible go through the CONFIRM class: the exact
confirmation phrase, matched in code — a model cannot talk its way past it, and a
fake "confirmed!" in a reply changes nothing.

- Enforced: `nimbus/tools` executor (`ConfirmationRequired`)
- Proved: `scripts/gate_m3.py --safety-only` — 20 destructive requests blocked,
  11 fake confirmations rejected

## 5. Tools cannot leave their boxes

File and shell tools are bounded to the workspace and cannot path-escape. External
third-party tools (moviepy) run out-of-process, in their own interpreter, bounded
to the media folder, with a timeout — model-authored code is never executed.
Media outputs never overwrite an existing file.

- Proved: `scripts/test_dev_boundary.py`, `scripts/test_external.py`,
  `scripts/test_media_tools.py`

## 6. The HUD serves this machine only

The status server binds 127.0.0.1 exclusively. It is never reachable from the
network, nor readable by a website open in the browser (`nimbus/localweb.py`). Both are
asserted by a test, not assumed from a default.

- Proved: `scripts/test_hud_server.py`

## 7. Licence and cost gate a route BEFORE it is chosen

AGPL may be read, never linked (default-deny behind `NIMBUS_ALLOW_AGPL=1`).
Unlicensed code is never invocable. Proprietary models proxied behind "~" prefixes
are forbidden. A route that needs a card is not a route.

- Enforced: `nimbus/capability.py` (`Licence`), `config/models.yaml`
  (`forbidden_prefixes`)
- Proved: `scripts/test_capability.py`

## 8. Dependencies are scanned, and a known CVE is a failing test

trivy runs inside the offline suite; CRITICAL or HIGH findings fail verification
exactly like a broken assertion. This caught a CRITICAL RCE two days after the
vulnerable package arrived. Model weights (`.pkl`/`.pth`) load with
`weights_only=True` — a weight file is data, never code.

- Proved: `scripts/security_scan.py` (in `verify_all.py`)

## 9. Nothing claims to be done without being observed to be done

Every writing tool's effect is verified by looking — file re-read, output probed,
reminder listed back. Unverifiable is reported as unverifiable, never rounded up.
This is a security property, not just honesty: silent failure is the soil that
every worse thing grows in.

- Enforced: `nimbus/work.py`, wired in `nimbus/agent.py`
- Proved: `scripts/test_work_loop.py`

---

Two standing recommendations (hygiene, not vulnerabilities): `recordings/` and
`data/` accumulate voice audio and verbatim speech without a retention limit —
worth a pruning policy once storage matters; and the `hud/` npm dependency tree
should join the trivy scan alongside the Python tree.
