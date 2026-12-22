"""Nimbus SFT round — self-contained, runs on a FREE Kaggle GPU (T4).

The instruction/warmth/reasoning round. Trains the local model (qwen2.5-3b) on the
173,979 unified SFT examples so it follows directions, converses fluently, reasons
step by step, and answers with calm empathy. Run this FIRST; the DPO round
(kaggle_dpo.py) refines the SFT'd model afterward — the Zephyr/Tulu-3 recipe.

All SFT sources are public academic datasets — no Class L, nothing of yours travels.

HOW TO RUN: same as kaggle_dpo.py. New Notebook -> GPU T4 -> Add Input the
sft_unified.jsonl dataset -> paste this file -> Run All. Download
/kaggle/working/sft_adapter when done, then feed it to the DPO round.
"""

import glob
import json
import subprocess
import sys

# Kaggle's base image ships torch + transformers but NOT trl/peft/bitsandbytes. The
# kernel has internet on, so install them FIRST, before importing them - the previous
# run died on `ModuleNotFoundError: No module named 'trl'` for exactly this reason.
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "trl", "peft", "bitsandbytes", "accelerate", "datasets"], check=True)

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
OUT_DIR = "/kaggle/working/sft_adapter"


def find_data() -> str:
    hits = glob.glob("/kaggle/input/**/sft_unified.jsonl", recursive=True)
    if not hits:
        hits = glob.glob("/kaggle/input/**/*.jsonl", recursive=True)
    if not hits:
        raise SystemExit("no .jsonl under /kaggle/input — Add Input the SFT dataset")
    return hits[0]


def main() -> None:
    assert torch.cuda.is_available(), "enable GPU (Settings -> Accelerator -> GPU T4)"
    path = find_data()
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    print(f"SFT on {len(rows)} examples from {path}")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Format each example as one chat turn: the prompt (which already carries any
    # multi-turn context) then the assistant completion, via the model's own template.
    def to_text(r: dict) -> dict:
        msgs = [{"role": "user", "content": r["prompt"]},
                {"role": "assistant", "content": r["completion"]}]
        return {"text": tok.apply_chat_template(msgs, tokenize=False)}

    ds = Dataset.from_list(rows).map(to_text, remove_columns=list(rows[0].keys()))

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb, device_map="auto", torch_dtype=torch.float16)

    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                          task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])

    cfg = SFTConfig(
        output_dir=OUT_DIR, per_device_train_batch_size=2, gradient_accumulation_steps=8,
        learning_rate=2e-4, num_train_epochs=1, logging_steps=25, save_strategy="epoch",
        max_length=1536, warmup_ratio=0.03, lr_scheduler_type="cosine",
        fp16=True, gradient_checkpointing=True, packing=True, report_to=[])

    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds,
                         processing_class=tok, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    print(f"\nDone. Download {OUT_DIR}. Next: the DPO round (kaggle_dpo.py) on top.")


if __name__ == "__main__":
    main()
