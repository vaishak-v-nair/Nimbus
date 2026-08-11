"""The full curated run, unattended: SFT -> DPO -> canary. No babysitting required.

Written to run for ~11 hours WITHOUT an assistant watching it. Every step that could
need a human decision has already been decided; everything else is checked in code and
written to a status file you can read at a glance.

  .venv\\Scripts\\python.exe scripts\\overnight_train.py

Check progress any time (cheap, no tokens, no AI):
  type data\\nimbus_dataset\\TRAINING_STATUS.txt

WHAT IT DOES, in order:
  1. verifies CUDA torch is installed (uv run silently reverts it to CPU — the trap
     documented in setup_training.py) and reinstalls it if not
  2. SFT round on the curated 13k subset          ~6h
  3. DPO round on the curated 7k subset, CHAINED on the SFT adapter   ~5h
  4. the hallucination canary — base vs tuned on a city that does not exist
  5. writes the verdict

If a stage fails, the ones after it do NOT run: a DPO round on top of a broken SFT
adapter would waste five hours proving nothing. The status file says which stage
failed and where the log is.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "nimbus_dataset"
STATUS = D / "TRAINING_STATUS.txt"
LOGS = ROOT / "data" / "training_logs"
PY = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
TORCH = "torch==2.6.0+cu124"
CU_INDEX = "https://download.pytorch.org/whl/cu124"


def keep_awake() -> bool:
    """Stop Windows sleeping mid-run. THIS IS NOT OPTIONAL - it is the reason the
    first overnight attempt died.

    The laptop slept at 22:40, three and a half hours in. The signature was
    unmistakable in hindsight: step time went 27s -> 62s -> 152s -> 277s as the GPU
    clocked down into suspend, then the process was killed with exit 1073807364
    (DBG_TERMINATE_PROCESS). I had warned about sleep in prose, which is not a
    safeguard - a machine does not read warnings.

    SetThreadExecutionState tells Windows this process needs the system awake. It is
    scoped to this process and reverts on exit, so it changes no system settings and
    leaves nothing behind. The display may still sleep; only the SYSTEM is held.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        ES_AWAYMODE_REQUIRED = 0x00000040
        ok = ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED)
        return bool(ok)
    except Exception:  # noqa: BLE001
        return False


def say(msg: str, append: bool = True) -> None:
    """One line to the status file and the console. The status file is the interface:
    a human (or a future session) can read it without running anything."""
    line = f"[{datetime.now():%Y-%m-%d %H:%M}] {msg}"
    print(line, flush=True)
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a" if append else "w", encoding="utf-8") as f:
        f.write(line + "\n")


def ensure_cuda() -> bool:
    """uv run reverts torch to the CPU wheel; training would then refuse. Fix it here
    rather than failing eleven hours of intent on a one-line environment problem."""
    probe = subprocess.run([str(PY), "-X", "utf8", "-c",
                            "import torch; print(torch.cuda.is_available())"],
                           capture_output=True, text=True)
    if "True" in probe.stdout:
        return True
    say("CUDA torch missing (uv run reverted it) — reinstalling...")
    subprocess.run(["uv", "pip", "install", TORCH, "--index-url", CU_INDEX], cwd=ROOT)
    probe = subprocess.run([str(PY), "-X", "utf8", "-c",
                            "import torch; print(torch.cuda.is_available())"],
                           capture_output=True, text=True)
    return "True" in probe.stdout


def stage(name: str, argv: list[str], log_name: str) -> bool:
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / log_name
    say(f"START {name}  (log: {log.relative_to(ROOT)})")
    t0 = time.time()
    with log.open("w", encoding="utf-8") as f:
        rc = subprocess.run([str(PY), "-X", "utf8", *argv], cwd=ROOT,
                            stdout=f, stderr=subprocess.STDOUT).returncode
    mins = (time.time() - t0) / 60
    if rc == 0:
        say(f"DONE  {name}  ({mins:.0f} min)")
        return True
    say(f"FAILED {name}  (exit {rc}, {mins:.0f} min) — see the log; later stages skipped")
    return False


def main() -> int:
    say("=== NIMBUS FULL CURATED TRAINING RUN ===", append=False)
    say("SFT 13k -> DPO 7k -> hallucination canary. Expect ~11 hours.")

    sft_data = D / "sft_subset.jsonl"
    dpo_data = D / "dpo_subset.jsonl"
    for p in (sft_data, dpo_data):
        if not p.is_file():
            say(f"MISSING {p.name} — run scripts/curate_subset.py first. Aborting.")
            return 1
    say(f"data: {sum(1 for _ in open(sft_data, encoding='utf-8'))} SFT + "
        f"{sum(1 for _ in open(dpo_data, encoding='utf-8'))} DPO examples")

    if not ensure_cuda():
        say("no CUDA torch — cannot train. Aborting.")
        return 1
    say("CUDA verified.")

    if keep_awake():
        say("sleep BLOCKED for the duration of this run (the last attempt died to it).")
    else:
        say("WARNING: could not block sleep — set Power & battery > Screen and sleep "
            "> 'When plugged in, put my device to sleep' to Never.")

    if not stage("SFT round", ["scripts/train_sft.py", "--data", str(sft_data),
                               "--max-len", "1024"], "sft.log"):
        return 1

    # DPO chains on the SFT adapter automatically (train_dpo looks for sft_adapter).
    if not stage("DPO round", ["scripts/train_dpo.py", "--data", str(dpo_data)],
                 "dpo.log"):
        return 1

    # The canary decides whether this is shippable. SFT alone INVENTED a population
    # for a city that does not exist; the DPO round is supposed to undo that.
    dpo_adapter = D / "dpo_adapter"
    ok = stage("hallucination canary", ["scripts/test_adapter.py", "--adapter",
                                        str(dpo_adapter)], "canary.log")
    say("")
    if ok:
        say("RESULT: PASS — grounding survived training. Adapter is shippable.")
        say(f"  next: {PY.name} scripts/finalize_model.py --adapter {dpo_adapter}")
    else:
        say("RESULT: the canary FAILED — the tuned model invents facts.")
        say("  Do NOT deploy. The DPO round did not restore grounding;")
        say("  more anti-hallucination weight is needed in the subset.")
    say("=== RUN COMPLETE ===")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
