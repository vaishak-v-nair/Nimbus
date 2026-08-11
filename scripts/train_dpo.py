"""DPO fine-tune of the local model on Nimbus's own preference pairs.

WHAT THIS TEACHES, and what it does not. The 12,242 pairs in data/nimbus_dataset are
`chosen` = grounded answer, `rejected` = hallucinated answer. So this teaches ONE
thing well: prefer the answer supported by the passage, refuse the invented one. It
is not a personality or an emotion trainer - those are a separate SFT step, because a
preference pair is a claim about which of two answers is better, not about how to feel.

WHERE IT CAN RUN, stated plainly because the honest answer is not "here, now":

  This machine has CPU-ONLY torch. DPO on a 3B model needs a CUDA GPU with 4-bit
  quantisation (bitsandbytes); on CPU it would run for days and OOM 16GB RAM first.
  So this script REFUSES on CPU rather than starting a run that cannot finish. Two
  real $0 paths, both in docs/TRAINING.md:

    LOCAL   reinstall the CUDA torch stack (`uv run scripts/setup_training.py`) and
            train here. The RTX 3050's 6GB just fits a 3B QLoRA DPO; it is tight and
            Windows bitsandbytes is fiddly, but it works.
    CLOUD   run this same script on a free Kaggle/Colab GPU (you have a Kaggle key),
            pull back the ~30MB LoRA adapter, merge, convert to GGUF, load in Ollama.
            Nothing about $0-forever changes: the trained model runs local at inference.

`--check` validates the data and the environment and runs ANYWHERE, so the pipeline
is verifiable without a GPU.

  uv run scripts/train_dpo.py --check
  uv run scripts/train_dpo.py            # trains, or refuses with the path to fix it
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "nimbus_dataset" / "dpo.jsonl"
OUT = ROOT / "data" / "nimbus_dataset" / "dpo_adapter"
BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"     # the HF twin of the Ollama qwen2.5:3b


def load_pairs(data: Path | None = None) -> list[dict]:
    path = data or DATA
    if not path.is_file():
        raise SystemExit(f"no preference data at {path} - run curate_subset.py / unify_dpo.py")
    rows = []
    with open(path, encoding="utf-8") as f:      # open()-iter, not splitlines (Unicode LS)
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def check() -> int:
    rows = load_pairs()
    bad = [i for i, r in enumerate(rows)
           if not {"prompt", "chosen", "rejected"} <= set(r)
           or not r["chosen"].strip() or not r["rejected"].strip()
           or r["chosen"].strip() == r["rejected"].strip()]
    print(f"data: {len(rows)} pairs, {len(bad)} malformed")
    if bad:
        print(f"  first bad rows: {bad[:5]}")

    try:
        import torch
        cuda = torch.cuda.is_available()
        print(f"torch: {torch.__version__}   cuda: {cuda}")
    except Exception as e:  # noqa: BLE001
        print(f"torch: MISSING ({type(e).__name__})")
        cuda = False
    for mod in ("transformers", "peft", "trl", "datasets", "bitsandbytes"):
        try:
            m = __import__(mod)
            print(f"  {mod}: {getattr(m, '__version__', 'ok')}")
        except Exception:  # noqa: BLE001
            print(f"  {mod}: MISSING")

    print()
    if not cuda:
        print("VERDICT: cannot train here — torch is CPU-only. This is expected.")
        print("  -> local:  uv run scripts/setup_training.py   (installs CUDA stack)")
        print("  -> cloud:  run this on a free Kaggle GPU, see docs/TRAINING.md")
    else:
        print("VERDICT: GPU present. `uv run scripts/train_dpo.py` will train.")
    return 1 if bad else 0


def train(args: argparse.Namespace) -> int:
    import torch

    if not torch.cuda.is_available():
        print("REFUSING to train on CPU-only torch: a 3B DPO run here would take days "
              "and exhaust 16GB RAM before finishing.\n"
              "Fix it one of two ways (both $0):\n"
              "  uv run scripts/setup_training.py     # CUDA stack, train on the 3050\n"
              "  or run this script on a free Kaggle GPU (docs/TRAINING.md)")
        return 2

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    rows = load_pairs(Path(args.data) if args.data else None)
    ds = Dataset.from_list([{"prompt": r["prompt"], "chosen": r["chosen"],
                             "rejected": r["rejected"]} for r in rows])

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # 4-bit base so a 3B fits the 3050's 6GB; LoRA adapters are the only trained weights.
    # bf16 on Ampere+ / fp16 else — bf16 skips the fp16 GradScaler that cannot unscale
    # bf16 grads (the crash the SFT round hit on its first optimizer step).
    bf16 = torch.cuda.is_bf16_supported()
    dt = torch.bfloat16 if bf16 else torch.float16
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=dt, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb, device_map="auto", dtype=dt,
        attn_implementation="sdpa")

    # SFT -> DPO: if the local SFT round already ran, start from the instruction-tuned
    # model instead of the raw base. Merge the SFT adapter in, then DPO a fresh one on
    # top. Falls back to DPO-on-base if the SFT round has not been run yet.
    sft_adapter = ROOT / "data" / "nimbus_dataset" / "sft_adapter"
    if (sft_adapter / "adapter_config.json").is_file():
        from peft import PeftModel

        print(f"chaining on the SFT adapter at {sft_adapter} (SFT -> DPO)")
        model = PeftModel.from_pretrained(model, str(sft_adapter)).merge_and_unload()
    else:
        print("no local SFT adapter — DPO on the base model")

    peft_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])

    cfg = DPOConfig(
        output_dir=str(OUT), per_device_train_batch_size=1,
        gradient_accumulation_steps=16, learning_rate=5e-5, num_train_epochs=args.epochs,
        logging_steps=10, save_steps=200, beta=0.1, max_length=1024, max_prompt_length=768,
        bf16=bf16, fp16=not bf16, gradient_checkpointing=True,
        group_by_length=True, report_to=[])

    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds,
                         processing_class=tok, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(str(OUT))
    print(f"\nLoRA adapter saved to {OUT}")
    print("Next: merge + convert to GGUF and load in Ollama — see docs/TRAINING.md.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="validate data + environment, no training (runs anywhere)")
    ap.add_argument("--data", default=None, help="jsonl path (default dpo.jsonl); use "
                    "data/nimbus_dataset/dpo_subset.jsonl for the curated run")
    ap.add_argument("--epochs", type=float, default=1.0)
    args = ap.parse_args()
    return check() if args.check else train(args)


if __name__ == "__main__":
    sys.exit(main())
