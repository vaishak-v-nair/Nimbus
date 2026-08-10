"""Bring a trained adapter home: merge it into the base and register it with Ollama.

Run this LOCALLY after the Kaggle round(s) finish and you have downloaded the adapter
(dpo_adapter for the full SFT->DPO chain, since the DPO kernel merges the SFT adapter
in first). It:

  1. merges the LoRA adapter into Qwen2.5-3B (peft merge_and_unload) -> a plain HF model
  2. writes an Ollama Modelfile
  3. prints the exact GGUF-convert + `ollama create` commands (GGUF conversion needs
     llama.cpp, which is environment-specific, so that one step is shown, not guessed)

Then point config/models.yaml's local route at the new model and re-run the eval — the
benchmark gate decides whether the fine-tune actually beat the baseline before it ships.
A trained model that does not win does not get kept; same rule as every other change.

  uv run scripts/finalize_model.py --adapter path/to/dpo_adapter --name nimbus-qwen
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="downloaded LoRA adapter folder")
    ap.add_argument("--name", default="nimbus-qwen", help="Ollama model name")
    ap.add_argument("--out", default=str(ROOT / "models" / "merged"),
                    help="where to write the merged HF model")
    args = ap.parse_args()

    adapter = Path(args.adapter)
    if not (adapter / "adapter_config.json").is_file():
        raise SystemExit(f"{adapter} is not a LoRA adapter (no adapter_config.json). "
                         "Download the *_adapter folder from the Kaggle kernel output.")

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"missing a training dep ({type(e).__name__}). "
                         "Run scripts/setup_training.py, or do the merge on Kaggle.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"loading base {BASE_MODEL} (CPU is fine for a one-time merge, just slow)...")
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16)
    print(f"merging adapter {adapter}...")
    merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    merged.save_pretrained(str(out))
    AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(str(out))
    print(f"merged model -> {out}")

    modelfile = out / "Modelfile"
    modelfile.write_text(f"FROM ./{args.name}.gguf\n"
                         'PARAMETER temperature 0.3\n'
                         'PARAMETER stop "<|im_end|>"\n', encoding="utf-8")
    print(f"wrote {modelfile}")

    print("\nOne manual step remains — convert to GGUF (needs llama.cpp):")
    print("  git clone https://github.com/ggerganov/llama.cpp")
    print(f"  python llama.cpp/convert_hf_to_gguf.py {out} --outfile {out}/{args.name}.gguf "
          "--outtype q4_k_m")
    print(f"  cd {out} && ollama create {args.name} -f Modelfile")
    print(f"\nThen in config/models.yaml, point the LOCAL route at '{args.name}':")
    print("  local:  [ollama_local]   # with pinned_model: " + args.name)
    print("and re-run the eval — the benchmark gate keeps it only if it beats the baseline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
