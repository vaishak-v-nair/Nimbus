> **Status, 2026-12-19: training is paused, deliberately.** The SFT round made the model
> invent facts (the hallucination canary caught it), and the Aug 11 overnight run died
> at step 10/312 with `CUBLAS_STATUS_EXECUTION_FAILED` - bf16 GEMMs on a 6 GB card that
> other apps were already using 4.8 GB of. The local floor is now stock open models
> that pass a real tool-call probe (`scripts/route_census.py`): `qwen3:1.7b` for
> commands and the gate judge, `qwen3.5:4b` for chat and reasoning, both with thinking
> off (`reasoning_effort: none`). Resume only with a NARROW dataset - tool calls and
> grounded refusals, not 235k rows of general chat - on Kaggle rather than the laptop,
> and only ship what beats the stock model on the canary.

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

### Path B — free Kaggle GPU (recommended, ready to run)
Everything is prepared. The training script is `training/kaggle_dpo.py` (self-
contained, no local deps) and the data is `data/nimbus_dataset/dpo_cloud.jsonl`.

**Upload the CLOUD file, never `dpo.jsonl`.** `dpo_cloud.jsonl` is the Class-L-stripped
copy — 12,241 public academic pairs, none of your speech — produced and verified by
`uv run scripts/export_cloud_dpo.py`. The full `dpo.jsonl` contains a `correction`
pair built from something you actually said; that is Class L and must not leave this
machine.

1. kaggle.com → New Notebook → Settings → Accelerator → **GPU T4 x2**.
2. Upload `dpo_cloud.jsonl` as a Kaggle Dataset, then **Add Input** it to the notebook.
3. Paste `training/kaggle_dpo.py` into a cell, **Run All**. ~1–2 hours.
4. Download `/kaggle/working/dpo_adapter` (the LoRA, ~30MB).

*(Full automation via the Kaggle API needs `KAGGLE_USERNAME` too — only `KAGGLE_API_KEY`
is set. Add the username to `.env` and the push can be scripted; until then it's the
manual 4 steps above, which take about five minutes to set up.)*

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
