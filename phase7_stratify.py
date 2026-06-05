# Run: python phase7_stratify.py
# Depends on: phase6_decontaminate.py (data/decontaminated.jsonl) + data/sources.jsonl

import json
import math
from pathlib import Path

BASE_DIR     = Path(__file__).parent
DATA_DIR     = BASE_DIR / "data"
DECONTAM_IN  = DATA_DIR / "decontaminated.jsonl"
SOURCES_PATH = DATA_DIR / "sources.jsonl"
TRAIN_OUT    = DATA_DIR / "springboot_v2.jsonl"
EVAL_OUT     = DATA_DIR / "springboot_v2_eval.jsonl"

TRAIN_FRAC = 0.70
EVAL_FRAC  = 0.20
# bottom 10% discarded

TARGET_TRAIN_MIN = 8_000
TARGET_TRAIN_MAX = 15_000


def load_repo_meta() -> dict[str, dict]:
    """Map full_name → {stars, license} from sources.jsonl."""
    if not SOURCES_PATH.exists():
        return {}
    meta: dict[str, dict] = {}
    for line in SOURCES_PATH.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
            meta[r["full_name"]] = {
                "stars":   r.get("stars", 0),
                "license": r.get("license", "unknown"),
            }
        except Exception:
            pass
    return meta


def estimate_cyclomatic(code: str) -> int:
    """Fast proxy for cyclomatic complexity: count branch keywords."""
    keywords = (
        "if ", "else if", "for ", "while ", "case ", "catch ",
        "&&", "||", " ? ",
    )
    return 1 + sum(code.count(kw) for kw in keywords)


def has_javadoc(code: str) -> bool:
    return "/**" in code


def compute_quality_score(pair: dict, repo_meta: dict[str, dict]) -> float:
    code        = pair["output"]
    source_repo = pair["metadata"].get("source_repo", "")
    meta        = repo_meta.get(source_repo, {})
    stars       = meta.get("stars", 0)

    # Star score: log-scaled, 1.0 at 10k stars
    star_score = min(math.log1p(stars) / math.log1p(10_000), 1.0)

    # Cyclomatic complexity: prefer 2–15
    cc = estimate_cyclomatic(code)
    if 2 <= cc <= 15:
        cc_score = 1.0
    elif cc < 2:
        cc_score = 0.3
    else:
        cc_score = max(0.0, 1.0 - (cc - 15) / 20)

    # Javadoc presence
    javadoc_score = 1.0 if has_javadoc(code) else 0.5

    # Verification tier
    verified = pair["metadata"].get("verified", "soft_verified")
    verify_score = {"verified": 1.0, "repaired": 0.8, "soft_verified": 0.6}.get(
        verified, 0.4
    )

    # Line count: prefer 50–250 lines
    lines = pair["metadata"].get("line_count", 100)
    if 50 <= lines <= 250:
        line_score = 1.0
    elif lines < 50:
        line_score = 0.7
    else:
        line_score = max(0.3, 1.0 - (lines - 250) / 500)

    return round(
        0.30 * star_score
        + 0.25 * cc_score
        + 0.20 * verify_score
        + 0.15 * javadoc_score
        + 0.10 * line_score,
        4,
    )


def to_final_record(pair: dict, repo_meta: dict[str, dict]) -> dict:
    source_repo = pair["metadata"].get("source_repo", "")
    license_    = repo_meta.get(source_repo, {}).get("license", "")
    return {
        "instruction": pair["instruction"],
        "input":       pair["input"],
        "output":      pair["output"],
        "metadata": {
            "source_repo":   source_repo,
            "license":       license_,
            "verified":      pair["metadata"].get("verified", ""),
            "quality_score": pair["metadata"].get("quality_score", 0.0),
        },
    }


def main() -> None:
    print("=" * 70)
    print("  PHASE 7 — Quality Stratification")
    print("=" * 70)

    if not DECONTAM_IN.exists():
        raise FileNotFoundError(
            f"{DECONTAM_IN} not found. Run phase6_decontaminate.py first."
        )

    pairs     = [
        json.loads(line)
        for line in DECONTAM_IN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    repo_meta = load_repo_meta()
    print(f"  Pairs to score: {len(pairs):,}")

    # Score in place
    for pair in pairs:
        pair["metadata"]["quality_score"] = compute_quality_score(pair, repo_meta)

    # Sort descending
    pairs.sort(key=lambda p: p["metadata"]["quality_score"], reverse=True)

    n_total = len(pairs)
    n_train = int(n_total * TRAIN_FRAC)
    n_eval  = int(n_total * EVAL_FRAC)

    train_pairs = pairs[:n_train]
    eval_pairs  = pairs[n_train : n_train + n_eval]
    discarded   = pairs[n_train + n_eval :]

    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        for p in train_pairs:
            f.write(json.dumps(to_final_record(p, repo_meta)) + "\n")

    with open(EVAL_OUT, "w", encoding="utf-8") as f:
        for p in eval_pairs:
            f.write(json.dumps(to_final_record(p, repo_meta)) + "\n")

    print(f"\n  Total scored:   {n_total:,}")
    print(f"  Training set:   {len(train_pairs):,}  → {TRAIN_OUT.name}")
    print(f"  Eval set:       {len(eval_pairs):,}   → {EVAL_OUT.name}")
    print(f"  Discarded:      {len(discarded):,}    (bottom 10% by quality score)")

    if not (TARGET_TRAIN_MIN <= len(train_pairs) <= TARGET_TRAIN_MAX):
        print(f"\n  WARNING: training set size {len(train_pairs):,} is outside "
              f"target {TARGET_TRAIN_MIN:,}–{TARGET_TRAIN_MAX:,}.")
        if len(train_pairs) < TARGET_TRAIN_MIN:
            print("  Consider: collecting more repos, lowering MIN_STARS,")
            print("  or relaxing the verification pass threshold in phase5.")

    # Quality score stats
    scores = [p["metadata"]["quality_score"] for p in train_pairs]
    if scores:
        print(f"\n  Quality score (train): "
              f"min={min(scores):.3f}  median={sorted(scores)[len(scores)//2]:.3f}  "
              f"max={max(scores):.3f}")

    print("  Next step: python phase8_report.py")


if __name__ == "__main__":
    main()
