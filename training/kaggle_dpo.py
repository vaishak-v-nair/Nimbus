"""Nimbus DPO fine-tune — self-contained, runs on a FREE Kaggle GPU (T4).

This trains the local model (qwen2.5-3b) on Nimbus's preference pairs to prefer the
grounded answer over the hallucinated one. It is written to run on Kaggle with zero
edits: it reads the uploaded pairs from /kaggle/input and writes a ~30MB LoRA adapter
to /kaggle/working that you download and load into Ollama at home. $0 throughout —
Kaggle's GPU is free, and inference stays local.

HOW TO RUN (5 minutes of setup, then it trains itself):
  1. kaggle.com -> Create -> New Notebook. Settings -> Accelerator -> GPU T4 x2.
  2. Add data: upload data/nimbus_dataset/dpo_cloud.jsonl as a new Kaggle Dataset,
     then "Add Input" it to the notebook. (dpo_cloud.jsonl is the CLASS-L-STRIPPED
     copy - only public academic pairs, none of your speech. Made by
     scripts/export_cloud_dpo.py.)
  3. Paste this whole file into a cell and Run All. ~1-2 hours on the T4.
  4. Download /kaggle/working/dpo_adapter. Merge + GGUF + Ollama per docs/TRAINING.md.

It finds the input file wherever Kaggle mounts it, so the dataset name does not matter.
"""

import glob
import json
import os
import subprocess
import sys

# Kaggle ships torch + transformers but NOT trl/peft/bitsandbytes; internet is on, so
# install them before importing (same fix as the SFT kernel - a missing trl killed it).
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "trl", "peft", "bitsandbytes", "accelerate", "datasets"], check=True)

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
OUT_DIR = "/kaggle/working/dpo_adapter"


def find_pairs() -> str:
    """Locate dpo_cloud.jsonl under /kaggle/input regardless of the dataset name."""
    hits = glob.glob("/kaggle/input/**/dpo_unified_cloud.jsonl", recursive=True) or glob.glob("/kaggle/input/**/dpo_cloud.jsonl", recursive=True)
    if not hits:
        hits = glob.glob("/kaggle/input/**/*.jsonl", recursive=True)
    if not hits:
        raise SystemExit("no .jsonl found under /kaggle/input — did you Add Input the dataset?")
    return hits[0]


def main() -> None:
    assert torch.cuda.is_available(), "enable the GPU accelerator (Settings -> GPU T4)"
    path = find_pairs()
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    # Safety belt: this file must never carry Class L. Drop the 'correction' source
    # (the user's own speech) if one somehow rode along — defence in depth, not a
    # single gate. EXCLUDE Class L rather than allowlist specific public sources, so
    # the unified set's many public datasets all pass while Class L never does.
    rows = [r for r in rows if r.get("source") != "correction"]
    print(f"training on {len(rows)} public preference pairs from {path}")

    ds = Dataset.from_list([{"prompt": r["prompt"], "chosen": r["chosen"],
                             "rejected": r["rejected"]} for r in rows])

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb, device_map="auto", torch_dtype=torch.float16)

    # THE RECIPE IS SFT -> DPO. If the SFT adapter from the first round was added as an
    # input (Add Data -> the sft_adapter output), DPO starts from the INSTRUCTION-TUNED
    # model instead of the raw base - which is the whole point of the two-round shape.
    # Merge it in, then train a fresh DPO adapter on top. If no SFT adapter is present,
    # this falls back to DPO on the base, which still works, just with less uplift.
    sft = glob.glob("/kaggle/input/**/sft_adapter", recursive=True) or \
        glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
    if sft:
        from peft import PeftModel

        sft_dir = sft[0].replace("/adapter_config.json", "")
        print(f"chaining on the SFT adapter at {sft_dir} (SFT -> DPO)")
        model = PeftModel.from_pretrained(model, sft_dir)
        model = model.merge_and_unload()
    else:
        print("no SFT adapter found — DPO on the base model (SFT round not chained)")

    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                          task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])

    cfg = DPOConfig(
        output_dir=OUT_DIR, per_device_train_batch_size=2, gradient_accumulation_steps=8,
        learning_rate=5e-5, num_train_epochs=1, logging_steps=20, save_strategy="epoch",
        beta=0.1, max_length=1024, max_prompt_length=768, warmup_ratio=0.05,
        lr_scheduler_type="cosine", fp16=True, gradient_checkpointing=True, report_to=[])

    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds,
                         processing_class=tok, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    print(f"\nDone. Download {OUT_DIR} (the LoRA adapter, ~30MB).")
    print("At home: merge into the base, convert to GGUF, `ollama create nimbus-qwen`.")
    print("Then point config/models.yaml's local route at it and let the gate decide.")


if __name__ == "__main__":
    main()
