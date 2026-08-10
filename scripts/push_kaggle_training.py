"""Automate the Kaggle training run: upload data, create the kernel, start it.

Needs working auth (scripts/setup_kaggle.py green). DRY-RUN by default — it prints
exactly what it would create and uploads NOTHING until you pass --run. Uploading data
and creating a public compute job under your account is a real, outward action, so it
is never the default.

  uv run scripts/push_kaggle_training.py            # dry run: show the plan
  uv run scripts/push_kaggle_training.py --run      # actually upload + start training

What --run does:
  1. uploads data/nimbus_dataset/dpo_unified_cloud.jsonl as a PRIVATE Kaggle dataset
     (public academic pairs only — Class L was stripped and verified by unify_dpo)
  2. pushes training/kaggle_dpo.py as a GPU kernel that reads that dataset
  3. starts it; you download the adapter from the kernel output when it finishes
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLOUD = ROOT / "data" / "nimbus_dataset" / "dpo_unified_cloud.jsonl"
SCRIPT = ROOT / "training" / "kaggle_dpo.py"


def _auth():
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=True)
    key = os.environ.get("KAGGLE_KEY") or os.environ.get("KAGGLE_API_KEY")
    user = os.environ.get("KAGGLE_USERNAME")
    if not (user and key):
        raise SystemExit("Kaggle auth not set up — run scripts/setup_kaggle.py first "
                         "(needs KAGGLE_USERNAME in .env).")
    os.environ["KAGGLE_KEY"] = key
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api, user


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="actually upload + start (else dry run)")
    args = ap.parse_args()

    if not CLOUD.is_file():
        raise SystemExit(f"{CLOUD.name} missing — run scripts/unify_dpo.py first")
    rows = sum(1 for _ in open(CLOUD, encoding="utf-8"))
    ds_slug = "nimbus-dpo-unified"
    kernel_slug = "nimbus-dpo-train"

    if not args.run:
        print("DRY RUN — nothing uploaded. With --run this would:")
        print(f"  1. upload {CLOUD.name} ({rows} public pairs) as PRIVATE dataset "
              f"'<user>/{ds_slug}'")
        print(f"  2. push {SCRIPT.name} as GPU kernel '<user>/{kernel_slug}'")
        print("  3. start it (GPU T4, ~1-2h); download /kaggle/working/dpo_adapter after")
        print("\nRe-run with --run once `uv run scripts/setup_kaggle.py` is green.")
        return 0

    api, user = _auth()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # --- dataset package ---
        dsdir = td / "ds"
        dsdir.mkdir()
        (dsdir / CLOUD.name).write_bytes(CLOUD.read_bytes())
        (dsdir / "dataset-metadata.json").write_text(json.dumps({
            "title": "Nimbus DPO unified", "id": f"{user}/{ds_slug}",
            "licenses": [{"name": "CC-BY-4.0"}]}), encoding="utf-8")
        print(f"uploading dataset {user}/{ds_slug} ({rows} pairs)...")
        api.dataset_create_new(str(dsdir), public=False, quiet=False)

        # --- kernel package ---
        kdir = td / "k"
        kdir.mkdir()
        (kdir / "kaggle_dpo.py").write_bytes(SCRIPT.read_bytes())
        (kdir / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{user}/{kernel_slug}", "title": "Nimbus DPO train",
            "code_file": "kaggle_dpo.py", "language": "python", "kernel_type": "script",
            "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{user}/{ds_slug}"]}), encoding="utf-8")
        print(f"pushing + starting kernel {user}/{kernel_slug} (GPU)...")
        api.kernels_push(str(kdir))
        print(f"\nStarted. Watch: https://kaggle.com/code/{user}/{kernel_slug}")
        print("When it finishes, download dpo_adapter from the kernel Output tab.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
