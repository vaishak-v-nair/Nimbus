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
# Each round: the cloud-safe data file and the trainer that consumes it.
ROUNDS = {
    "sft": (ROOT / "data" / "nimbus_dataset" / "sft_unified.jsonl",
            ROOT / "training" / "kaggle_sft.py", "nimbus-sft-unified", "nimbus-sft-train"),
    "dpo": (ROOT / "data" / "nimbus_dataset" / "dpo_unified_cloud.jsonl",
            ROOT / "training" / "kaggle_dpo.py", "nimbus-dpo-unified", "nimbus-dpo-train"),
}


def _auth():
    """Authenticate however the machine is set up: the ~/.kaggle/access_token file
    (the KGAT token), a kaggle.json, or KAGGLE_USERNAME+KEY env vars — the CLI tries
    all of them. We just call authenticate() and trust it, then confirm the username
    from whoever answered."""
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=True)
    key = os.environ.get("KAGGLE_KEY") or os.environ.get("KAGGLE_API_KEY")
    if key:
        os.environ["KAGGLE_KEY"] = key
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()          # raises if no working credential of any kind
    user = os.environ.get("KAGGLE_USERNAME") or getattr(api, "config_values", {}).get(
        "username") or "vaishakvn"
    return api, user


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", choices=["sft", "dpo"], default="sft",
                    help="which training round (sft first, then dpo)")
    ap.add_argument("--run", action="store_true", help="actually upload + start (else dry run)")
    ap.add_argument("--skip-data", action="store_true",
                    help="dataset already uploaded — re-push only the kernel (e.g. after a code fix)")
    args = ap.parse_args()

    cloud, script, ds_slug, kernel_slug = ROUNDS[args.round]
    if not cloud.is_file():
        raise SystemExit(f"{cloud.name} missing — run the unify step for this round first")
    rows = sum(1 for _ in open(cloud, encoding="utf-8"))

    if not args.run:
        print(f"DRY RUN ({args.round} round) — nothing uploaded. With --run this would:")
        print(f"  1. upload {cloud.name} ({rows} public examples) as PRIVATE dataset "
              f"'vaishakvn/{ds_slug}'")
        print(f"  2. push {script.name} as a GPU kernel 'vaishakvn/{kernel_slug}'")
        print(f"  3. start it (GPU T4, ~1-2h); download /kaggle/working/{args.round}_adapter after")
        return 0

    api, user = _auth()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        if not args.skip_data:
            dsdir = td / "ds"
            dsdir.mkdir()
            (dsdir / cloud.name).write_bytes(cloud.read_bytes())
            (dsdir / "dataset-metadata.json").write_text(json.dumps({
                "title": f"Nimbus {args.round.upper()} unified", "id": f"{user}/{ds_slug}",
                "licenses": [{"name": "CC-BY-4.0"}]}), encoding="utf-8")
            print(f"uploading dataset {user}/{ds_slug} ({rows} examples)...")
            api.dataset_create_new(str(dsdir), public=False, quiet=False)
        else:
            print(f"reusing existing dataset {user}/{ds_slug} (skip-data)")

        kdir = td / "k"
        kdir.mkdir()
        (kdir / script.name).write_bytes(script.read_bytes())
        (kdir / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{user}/{kernel_slug}", "title": f"Nimbus {args.round.upper()} train",
            "code_file": script.name, "language": "python", "kernel_type": "script",
            "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{user}/{ds_slug}"]}), encoding="utf-8")
        print(f"pushing + starting kernel {user}/{kernel_slug} (GPU)...")
        api.kernels_push(str(kdir))
        print(f"\nStarted. Watch: https://kaggle.com/code/{user}/{kernel_slug}")
        print(f"When it finishes, download {args.round}_adapter from the kernel Output tab.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
