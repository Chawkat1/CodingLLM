# Run: python phase3_dedup.py
# Depends on: phase2_extract.py (data/chunks_raw.jsonl must exist)
# Requires: pip install datasketch

import hashlib
import json
from pathlib import Path

from datasketch import MinHash, MinHashLSH

BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
CHUNKS_IN  = DATA_DIR / "chunks_raw.jsonl"
CHUNKS_OUT = DATA_DIR / "chunks_deduped.jsonl"

MINHASH_THRESHOLD = 0.85
MINHASH_PERMS     = 128


def make_minhash(text: str, num_perm: int = MINHASH_PERMS) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    for token in text.lower().split():
        mh.update(token.encode("utf-8"))
    return mh


def main() -> None:
    print("=" * 70)
    print("  PHASE 3 — Deduplication (Exact + MinHash LSH)")
    print("=" * 70)

    if not CHUNKS_IN.exists():
        raise FileNotFoundError(f"{CHUNKS_IN} not found. Run phase2_extract.py first.")

    chunks = [
        json.loads(line)
        for line in CHUNKS_IN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"  Input: {len(chunks):,} chunks")

    # ── Step 1: Exact deduplication on raw_code hash ────────────────────
    seen_hashes: set[str] = set()
    after_exact: list[dict] = []

    for chunk in chunks:
        h = hashlib.sha256(chunk["raw_code"].encode()).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            after_exact.append(chunk)

    n_exact = len(chunks) - len(after_exact)
    print(f"  After exact dedup:  {len(after_exact):,}  (-{n_exact:,})")

    # ── Step 2: MinHash LSH near-deduplication ──────────────────────────
    lsh  = MinHashLSH(threshold=MINHASH_THRESHOLD, num_perm=MINHASH_PERMS)
    keep: list[dict] = []

    for idx, chunk in enumerate(after_exact):
        if idx % 5_000 == 0 and idx > 0:
            print(f"  MinHash: {idx:,}/{len(after_exact):,} ...")

        mh  = make_minhash(chunk["raw_code"])
        key = chunk["chunk_id"]

        if not lsh.query(mh):
            lsh.insert(key, mh)
            keep.append(chunk)

    n_near = len(after_exact) - len(keep)
    print(f"  After near-dedup:   {len(keep):,}  (-{n_near:,})")

    total_dropped = len(chunks) - len(keep)
    dedup_pct     = 100 * total_dropped / len(chunks)
    print(f"  Total dedup ratio:  {dedup_pct:.1f}%  (expected 30–50%)")

    if dedup_pct > 70:
        print("  WARNING: dedup ratio > 70% — check chunk extraction logic.")
    elif dedup_pct < 10:
        print("  WARNING: dedup ratio < 10% — threshold may be too tight.")

    with open(CHUNKS_OUT, "w", encoding="utf-8") as fout:
        for chunk in keep:
            fout.write(json.dumps(chunk) + "\n")

    print(f"\n  Saved: {len(keep):,} chunks → {CHUNKS_OUT}")
    print("  Next step: python phase4_synthesize.py")


if __name__ == "__main__":
    main()
