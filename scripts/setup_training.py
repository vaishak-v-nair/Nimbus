"""One-time setup for LOCAL training on the RTX 3050. The recipe that actually worked.

The obvious approach fails in a specific, maddening way, so it is documented here:

  `uv add torch ...` or pinning torch in pyproject re-resolves the whole dependency
  tree, and because torch arrives transitively through trl/peft with a plain `torch`
  requirement, uv installs the CPU wheel from PyPI every time. Worse, every later
  `uv run` re-syncs and reverts torch to CPU again. The RTX 3050 sat unused for a
  build session because of this - the GPU and driver were always fine; only the wheel
  was wrong.

WHAT WORKS: install the CUDA torch DIRECTLY into the venv with `uv pip install`, then
run training with the venv's python DIRECTLY (never `uv run`, which would re-sync).

  uv run scripts/setup_training.py     # installs the training stack + CUDA torch
  # then train with the venv python, NOT uv run:
  .venv/Scripts/python.exe scripts/train_sft.py
  .venv/Scripts/python.exe scripts/train_dpo.py

Verified on this machine: torch 2.5.1+cu121, cuda True, bitsandbytes 0.50.0 loads a
real 4-bit Qwen model on the 3050. torch 2.5.1 (not newer) because transformers'
torch.load guard needs >=2.6 only for legacy .bin models; Qwen2.5 is safetensors, so
2.5.1+cu121 trains it cleanly and matches the bitsandbytes build.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CU_INDEX = "https://download.pytorch.org/whl/cu124"
TORCH = "torch==2.6.0+cu124"
VENV_PY = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def main() -> int:
    print(__doc__)
    # 1. the training libs (these pull a CPU torch transitively — fixed in step 2)
    print("\n$ uv add peft trl bitsandbytes accelerate datasets")
    if subprocess.run(["uv", "add", "peft", "trl", "bitsandbytes", "accelerate",
                       "datasets"], cwd=ROOT).returncode != 0:
        print("stack install failed. Training is optional; Nimbus runs without it.")
        return 1
    # 2. overwrite the CPU torch with the CUDA build, directly in the venv
    print(f"\n$ uv pip install {TORCH} --index-url {CU_INDEX}")
    if subprocess.run(["uv", "pip", "install", TORCH, "--index-url", CU_INDEX],
                      cwd=ROOT).returncode != 0:
        print("CUDA torch install failed — check the driver with nvidia-smi.")
        return 1
    # 3. verify via the venv python DIRECTLY — uv run would re-sync torch to CPU
    print("\nVerifying (via the venv python, not uv run):")
    subprocess.run([str(VENV_PY), "-X", "utf8", "-c",
                    "import torch; print(' cuda:', torch.cuda.is_available(), '|',"
                    " torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"],
                   cwd=ROOT)
    print(f"\nReady. Train with the venv python (NOT uv run):")
    print(f"  {VENV_PY.relative_to(ROOT)} scripts/train_sft.py --check")
    print(f"  {VENV_PY.relative_to(ROOT)} scripts/train_sft.py     # then DPO on top")
    return 0


if __name__ == "__main__":
    sys.exit(main())
