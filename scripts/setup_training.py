"""One-time setup for local DPO training on the RTX 3050. Opt-in, honest about the cost.

Run:  uv run scripts/setup_training.py

This swaps the CPU-only torch for the CUDA build and installs the training stack
(peft, trl, datasets, bitsandbytes). It is a large download (~2.5GB of CUDA wheels).
None of it touches the assistant's runtime — Nimbus infers on the Ollama model, which
is unaffected. You only need this to TRAIN; a trained adapter runs on the existing
$0 stack.

If the 3050's 6GB proves too tight (3B QLoRA DPO is right at the edge), the fallback
is a free Kaggle GPU — same train_dpo.py, no local install. See docs/TRAINING.md.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# cu121 matches the widely-available driver baseline; bump if your CUDA is newer.
TORCH_INDEX = "https://download.pytorch.org/whl/cu121"


def main() -> int:
    print(__doc__)
    steps = [
        ["uv", "pip", "install", "torch", "--index-url", TORCH_INDEX],
        ["uv", "add", "peft", "trl", "datasets", "bitsandbytes"],
    ]
    for cmd in steps:
        print("\n$", " ".join(cmd))
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            print("\nstep failed. Training is optional — Nimbus runs fine without it.")
            return 1
    print("\nVerifying CUDA is visible to torch...")
    subprocess.run([sys.executable, "-X", "utf8", "-c",
                    "import torch; print('cuda', torch.cuda.is_available())"], cwd=ROOT)
    print("\nReady. Validate, then train:")
    print("  uv run scripts/train_dpo.py --check")
    print("  uv run scripts/train_dpo.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
