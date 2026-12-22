"""Download quality datasets and unify them into the nimbus training set — safely.

The workflow proposes datasets; this EXECUTES the plan, but trusts nothing it was
told. Two rules are enforced in code here, not by anyone's judgement:

  LICENCE IS CHECKED AT THE SOURCE. Before a single row is downloaded, the licence is
  read from the Hugging Face hub itself and refused unless it is on the permissive
  allowlist. The eventual release is commercial, so a non-commercial dataset is not a
  "maybe" — it never enters the corpus. Fail closed: an unreadable licence is refused,
  not assumed.

  THE SCHEMA IS THE SCHEMA. Every row is mapped to the nimbus format
  (dpo: {prompt,chosen,rejected}; sft: {prompt,completion}) and dropped if it does not
  fit — empty fields, chosen==rejected, missing keys. Garbage in a training set is
  worse than a smaller training set.

Driven by a manifest (the workflow's plan, as JSON). Downloads to a STAGING file for
review; it never silently overwrites the live dpo.jsonl.

  uv run scripts/ingest_datasets.py --manifest data/datasets/manifest.json
  uv run scripts/ingest_datasets.py --manifest ... --verify-only   # licences, no download
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "data" / "nimbus_dataset" / "ingested_staging.jsonl"

# The $0-commercial licence gate. Anything not starting with one of these is refused.
PERMISSIVE = ("apache-2.0", "mit", "cc-by-4.0", "cc-by-sa-4.0", "cc0-1.0",
              "odc-by", "cc-by-2.0", "cc-by-3.0", "openrail", "bsd")
# Explicit poison substrings — a licence containing any of these is refused even if it
# also matches a permissive prefix (e.g. "cc-by-nc").
NON_COMMERCIAL = ("-nc", "nc-", "-nd", "noncommercial", "research-only", "cc-by-nc")


def licence_of(hf_id: str) -> str | None:
    """The licence string from the hub, or None if it cannot be read."""
    from huggingface_hub import dataset_info

    try:
        info = dataset_info(hf_id)
    except Exception:  # noqa: BLE001
        return None
    cd = getattr(info, "card_data", None) or {}
    lic = (cd.get("license") if isinstance(cd, dict) else getattr(cd, "license", None))
    if isinstance(lic, list):
        lic = lic[0] if lic else None
    if not lic:
        for t in (getattr(info, "tags", None) or []):
            if t.startswith("license:"):
                lic = t.split(":", 1)[1]
                break
    return str(lic).lower() if lic else None


def permitted(lic: str | None) -> bool:
    if not lic:
        return False                       # fail closed
    if any(bad in lic for bad in NON_COMMERCIAL):
        return False
    return any(lic.startswith(ok) for ok in PERMISSIVE)


def _get(row: dict, path: str):
    """Field lookup supporting a.b.c dotted paths and list[i]."""
    cur = row
    for part in path.split("."):
        if part.endswith("]") and "[" in part:
            k, idx = part[:-1].split("[")
            cur = (cur.get(k) if k else cur)[int(idx)]
        else:
            cur = cur.get(part) if isinstance(cur, dict) else None
        if cur is None:
            return None
    return cur


def _row_ok(fmt: str, out: dict) -> bool:
    if fmt == "dpo":
        c, r = str(out.get("chosen", "")).strip(), str(out.get("rejected", "")).strip()
        return bool(out.get("prompt", "").strip()) and bool(c) and bool(r) and c != r
    return bool(str(out.get("prompt", "")).strip()) and bool(str(out.get("completion", "")).strip())


# Named extractors for schemas a flat field-map cannot express. Each takes a raw row
# and returns the nimbus dict, or None to skip. The mappings come from the workflow's
# plan; the licence gate and _row_ok still police everything they emit.
def _x_plain(row: dict, mapping: dict, fmt: str):
    return {k: ("" if _get(row, src) is None else str(_get(row, src)))
            for k, src in mapping.items()}


def _x_ultrafeedback(row: dict, mapping: dict, fmt: str):
    # chosen/rejected are 2-message lists [{role,content},...]; keep only pairs with a
    # real quality margin so the model learns from clear preferences, not coin flips.
    ch, rj = row.get("chosen") or [], row.get("rejected") or []
    if not ch or not rj:
        return None
    sc, sr = row.get("score_chosen"), row.get("score_rejected")
    if isinstance(sc, (int, float)) and isinstance(sr, (int, float)) and (sc - sr) < 1.0:
        return None
    return {"prompt": str(row.get("prompt", "")),
            "chosen": str(ch[-1].get("content", "")),
            "rejected": str(rj[-1].get("content", ""))}


def _x_helpsteer2(row: dict, mapping: dict, fmt: str):
    # response_1/response_2 + a signed preference_strength; sign picks the winner.
    ps = row.get("preference_strength")
    if not isinstance(ps, (int, float)) or ps == 0:
        return None
    r1, r2 = str(row.get("response_1", "")), str(row.get("response_2", ""))
    chosen, rejected = (r1, r2) if ps > 0 else (r2, r1)
    return {"prompt": str(row.get("prompt", "")), "chosen": chosen, "rejected": rejected}


_ROLE = {"human": "user", "gpt": "assistant", "assistant": "assistant",
         "user": "user", "system": "system", "prompter": "user"}


def _x_chat(row: dict, mapping: dict, fmt: str):
    """Any chat-shaped SFT source -> {prompt, completion}. Handles both {role,content}
    (tulu, smoltalk, ultrachat) and {from,value} (SlimOrca, Daring-Anteater) turn
    formats through one normaliser, because a second copy of this logic is a second
    place for it to drift. prompt = the conversation up to the final assistant turn;
    completion = that turn. One clean example per conversation."""
    field = mapping.get("messages", "messages")
    msgs = row.get(field) or []
    norm = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = _ROLE.get(str(m.get("role") or m.get("from") or "").lower(), "user")
        content = str(m.get("content") or m.get("value") or "").strip()
        if content:
            norm.append((role, content))
    last = next((i for i in range(len(norm) - 1, -1, -1) if norm[i][0] == "assistant"), None)
    if last is None or last == 0:
        return None
    prompt = "\n".join(f"{r}: {c}" for r, c in norm[:last])
    return {"prompt": prompt, "completion": norm[last][1]}


EXTRACTORS = {"plain": _x_plain, "ultrafeedback": _x_ultrafeedback,
              "helpsteer2": _x_helpsteer2, "chat": _x_chat}


def ingest_one(spec: dict, seen: set) -> tuple[list, str]:
    from datasets import load_dataset

    hf_id = spec["hf_id"]
    lic = licence_of(hf_id)
    if not permitted(lic):
        return [], f"REFUSED licence={lic!r}"
    fmt, mapping = spec["format"], spec.get("map", {})
    extract = EXTRACTORS[spec.get("extractor", "plain")]
    limit = int(spec.get("limit", 20000))
    try:
        ds = load_dataset(hf_id, spec.get("config"), split=spec.get("split", "train"),
                          streaming=True)
    except Exception as e:  # noqa: BLE001
        return [], f"load failed: {type(e).__name__}: {str(e)[:80]}"

    out_rows, kept, n = [], 0, 0
    for row in ds:
        n += 1
        if n > limit * 6 or kept >= limit:      # bound the stream
            break
        out = extract(row, mapping, fmt)
        if out is None:
            continue
        out = {k: ("" if v is None else str(v)) for k, v in out.items()}
        if not _row_ok(fmt, out):
            continue
        key = hashlib.sha1((out.get("prompt", "") + "|" +
                            out.get("chosen", out.get("completion", ""))).encode(),
                           usedforsecurity=False).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        out["source"] = hf_id
        out["format"] = fmt
        out_rows.append(out)
        kept += 1
    return out_rows, f"licence={lic} kept={len(out_rows)}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--verify-only", action="store_true",
                    help="check licences on the hub, download nothing")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    specs = manifest.get("datasets", manifest if isinstance(manifest, list) else [])

    if args.verify_only:
        print(f"{'dataset':52} {'licence':20} verdict")
        for s in specs:
            lic = licence_of(s["hf_id"])
            print(f"{s['hf_id']:52} {str(lic):20} "
                  f"{'PERMITTED' if permitted(lic) else 'REFUSED'}")
        return 0

    seen: set = set()
    total = 0
    with STAGE.open("w", encoding="utf-8") as f:
        for s in specs:
            rows, msg = ingest_one(s, seen)
            print(f"{s['hf_id']:52} {msg}")
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            total += len(rows)
    print(f"\n{total} rows -> {STAGE.relative_to(ROOT)} (staging; review before merging)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
