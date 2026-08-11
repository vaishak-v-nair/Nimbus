"""Local SFT fine-tune on the RTX 3050 — the instruction/warmth round.

Mirrors train_dpo.py: refuses on CPU-only torch (a 3B SFT there would run for days),
and is tuned for 6GB VRAM — 4-bit base, LoRA, gradient checkpointing, batch 1, a
conservative max_length. The 3050 is tight for a 3B; if it OOMs, drop --max-len to 768.

  uv run scripts/train_sft.py --check         validate data + environment, no training
  uv run scripts/train_sft.py                 train (or refuse with the path to fix it)
  uv run scripts/train_sft.py --limit 40000   train on a subset (faster first pass)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "nimbus_dataset" / "sft_unified.jsonl"
OUT = ROOT / "data" / "nimbus_dataset" / "sft_adapter"
BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"


def load_rows(limit: int | None, data: Path | None = None) -> list[dict]:
    path = data or DATA
    if not path.is_file():
        raise SystemExit(f"no SFT data at {path} — run unify_sft.py / curate_subset.py first")
    rows = []
    with open(path, encoding="utf-8") as f:            # open()-iter, not splitlines
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def check() -> int:
    rows = load_rows(None)
    bad = sum(1 for r in rows if not r.get("prompt", "").strip()
              or not r.get("completion", "").strip())
    print(f"data: {len(rows)} SFT examples, {bad} malformed")
    try:
        import torch
        cuda = torch.cuda.is_available()
        print(f"torch: {torch.__version__}   cuda: {cuda}"
              + (f"   device: {torch.cuda.get_device_name(0)}" if cuda else ""))
    except Exception as e:  # noqa: BLE001
        print(f"torch: MISSING ({type(e).__name__})"); cuda = False
    for mod in ("transformers", "peft", "trl", "datasets", "bitsandbytes"):
        try:
            print(f"  {mod}: {getattr(__import__(mod), '__version__', 'ok')}")
        except Exception:  # noqa: BLE001
            print(f"  {mod}: MISSING")
    print("\nVERDICT:", "GPU present — training will run." if cuda
          else "cannot train — need CUDA torch (scripts/setup_training.py).")
    return 1 if bad else 0


def train(args: argparse.Namespace) -> int:
    import torch

    if not torch.cuda.is_available():
        print("REFUSING to train on CPU-only torch — run scripts/setup_training.py first.")
        return 2

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    rows = load_rows(args.limit, Path(args.data) if args.data else None)
    print(f"training on {len(rows)} SFT examples")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def to_text(r: dict) -> dict:
        msgs = [{"role": "user", "content": r["prompt"]},
                {"role": "assistant", "content": r["completion"]}]
        return {"text": tok.apply_chat_template(msgs, tokenize=False)}

    ds = Dataset.from_list(rows).map(to_text, remove_columns=list(rows[0].keys()))

    # bf16 on Ampere+ (the RTX 3050 qualifies), fp16 otherwise. This is not a taste
    # call: the first run died with "_amp_..._unscale_ not implemented for BFloat16" -
    # the fp16 GradScaler cannot unscale bf16 grads. bf16 TRAINING skips the scaler
    # entirely (its exponent range needs no loss scaling), so the crash cannot recur.
    bf16 = torch.cuda.is_bf16_supported()
    dt = torch.bfloat16 if bf16 else torch.float16
    print(f"precision: {'bf16' if bf16 else 'fp16'}")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=dt, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb, device_map="auto", dtype=dt,
        attn_implementation="sdpa")

    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                          task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])

    # PACKING is the single biggest speedup available and it costs no quality.
    # Measured on this exact subset: median example is 294 tokens, but every one was
    # padded to max_len 1024 - so 62% of every forward pass was computing on padding.
    # Packing concatenates examples to fill each sequence instead. Same optimiser, same
    # data, ~2.6x fewer steps. Standard practice (Zephyr, Tulu-3), not a shortcut.
    cfg = SFTConfig(
        output_dir=str(OUT), per_device_train_batch_size=1,
        gradient_accumulation_steps=16, learning_rate=2e-4, num_train_epochs=args.epochs,
        logging_steps=10, save_steps=100, max_length=args.max_len, warmup_ratio=0.03,
        lr_scheduler_type="cosine", bf16=bf16, fp16=not bf16,
        gradient_checkpointing=True, packing=True, report_to=[])

    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds,
                         processing_class=tok, peft_config=peft_cfg)

    # RESUME. The first overnight attempt died at step 355 of 813 when the laptop slept
    # - three and a half hours of GPU time that must not be spent twice. Checkpoints
    # exist for exactly this; using the newest one is free and losing them is not.
    resume = None
    ckpts = sorted(OUT.glob("checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[1]) if p.name.split("-")[1].isdigit() else 0)
    if ckpts and not args.fresh:
        resume = str(ckpts[-1])
        print(f"RESUMING from {ckpts[-1].name} (pass --fresh to start over)")
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(str(OUT))
    tok.save_pretrained(str(OUT))
    print(f"\nSFT adapter saved to {OUT}. Next: scripts/train_dpo.py (DPO on top), "
          "then scripts/finalize_model.py.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--data", default=None, help="jsonl path (default sft_unified.jsonl); "
                    "use data/nimbus_dataset/sft_subset.jsonl for the curated overnight run")
    ap.add_argument("--limit", type=int, default=None, help="train on a subset")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore checkpoints and start over")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=1024, help="drop to 768 if it OOMs")
    args = ap.parse_args()
    return check() if args.check else train(args)


if __name__ == "__main__":
    sys.exit(main())
