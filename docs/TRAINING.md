# Training Nimbus's local model (DPO)

The 12,242 preference pairs in `data/nimbus_dataset/dpo.jsonl` teach the local model
one thing: **prefer the grounded answer, refuse the hallucinated one** (`chosen` is
supported by the passage, `rejected` is invented). This only shapes the *local* model
— the offline floor and the action classifier — not the frontier router, which is
already the main brain. So the leverage is bounded and honest: a better offline mode
and a sharper classifier, not a smarter Nimbus overall.

Validate anywhere (no GPU needed):
```
uv run scripts/train_dpo.py --check
```

## The compute reality

DPO on a 3B model needs a CUDA GPU with 4-bit quantisation. This laptop ships
**CPU-only torch**, so `train_dpo.py` refuses on CPU rather than starting a run that
would take days and exhaust 16GB RAM. Two $0 paths:

### Path A — local, on the RTX 3050 (6GB)
```
uv run scripts/setup_training.py      # swaps in CUDA torch + peft/trl/datasets/bitsandbytes
uv run scripts/train_dpo.py --check   # confirm cuda: True
uv run scripts/train_dpo.py           # ~1 epoch QLoRA DPO; hours, not minutes
```
6GB is *right at the edge* for a 3B QLoRA DPO. If it OOMs, drop `max_length` to 768
and keep `per_device_train_batch_size=1`. Windows bitsandbytes can be fiddly; if it
won't load, use Path B.

### Path B — free Kaggle GPU (recommended, you have a key)
1. Upload `dpo.jsonl` and `scripts/train_dpo.py` to a Kaggle notebook (GPU T4 x2,
   ~30h/week free).
2. `pip install peft trl datasets bitsandbytes` — Kaggle's torch is already CUDA.
3. Run `train_dpo.py`. The T4 trains a 3B QLoRA DPO comfortably.
4. Download the `dpo_adapter/` folder (the LoRA is ~30MB).

## Back to $0 inference (both paths)

The trained adapter runs on the existing free stack — nothing about $0-forever changes:
```
# merge the LoRA into the base and export GGUF
python -m mlx_lm.fuse ...              # or peft merge_and_unload + llama.cpp convert
# then register with Ollama
ollama create nimbus-qwen -f Modelfile # FROM ./merged.gguf
```
Point `config/models.yaml`'s local route at `nimbus-qwen`, re-run the eval, and let
the benchmark gate decide whether it actually improved before it ships. A fine-tune
that does not beat the baseline does not get kept — same rule as every other change.

## What about emotions / personality?

Preference pairs can't teach those — a pair says which answer is *better*, not how to
*feel*. That's a separate SFT step on the shortlisted emotion/persona datasets
(`data/datasets/shortlist-*.md`), and it shapes *tone*, not correctness. Worth doing,
but it's a different dataset and a different run — not folded into this DPO round.
