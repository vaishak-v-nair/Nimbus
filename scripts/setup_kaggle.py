"""Wire up Kaggle auth, and prove it works — so the training push can be automated.

The Kaggle CLI authenticates from two env vars: KAGGLE_USERNAME and KAGGLE_KEY. This
project's .env already holds KAGGLE_API_KEY (the secret); what is missing is the
USERNAME, which is a public handle, not a secret. This script:

  1. maps KAGGLE_API_KEY -> KAGGLE_KEY (the name the CLI actually reads)
  2. reads KAGGLE_USERNAME from .env
  3. calls the API and reports whether auth succeeds — a real check, not a guess

It never prints the key. If the username is missing it says exactly what to add and
where, and exits without pretending it is set up.

  uv run scripts/setup_kaggle.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=True)

    key = os.environ.get("KAGGLE_KEY") or os.environ.get("KAGGLE_API_KEY")
    user = os.environ.get("KAGGLE_USERNAME")
    if key:
        os.environ["KAGGLE_KEY"] = key       # the CLI reads KAGGLE_KEY, not *_API_KEY

    if not user:
        print("Kaggle username not set.")
        print("Add ONE line to .env (your public Kaggle handle, not a secret):")
        print("    KAGGLE_USERNAME=your_kaggle_handle")
        print("then re-run this. The key is already present.")
        return 2
    if not key:
        print("KAGGLE_API_KEY missing from .env — cannot authenticate.")
        return 2

    # A real auth check: list your own kernels. Fails loudly on bad creds.
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        me = api.kernels_list(mine=True, page_size=1)
        print(f"authenticated as {user!r}. Kaggle API is live.")
        print(f"  (kernels visible: {'yes' if me is not None else 'none yet'})")
    except Exception as e:  # noqa: BLE001
        print(f"authentication FAILED ({type(e).__name__}): {str(e)[:160]}")
        print("Check the username matches the account the API key was issued for.")
        return 1

    print("\nReady: `uv run scripts/push_kaggle_training.py` can now create + run the "
          "training kernel automatically.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
