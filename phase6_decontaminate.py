# Run: python phase6_decontaminate.py
# Depends on: phase5_verify.py (data/verified_pairs.jsonl must exist)
# Requires: pip install datasets requests
# Optional env: GITHUB_TOKEN (speeds up Spring guides scraping)

import json
import os
from pathlib import Path

import requests
from datasets import load_dataset

BASE_DIR     = Path(__file__).parent
DATA_DIR     = BASE_DIR / "data"
BENCH_DIR    = DATA_DIR / "benchmarks"
VERIFIED_IN  = DATA_DIR / "verified_pairs.jsonl"
DECONTAM_OUT = DATA_DIR / "decontaminated.jsonl"

BENCH_DIR.mkdir(parents=True, exist_ok=True)
NGRAM_N = 10


def get_ngrams(text: str, n: int = NGRAM_N) -> set[str]:
    tokens = text.lower().split()
    if len(tokens) < n:
        return set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def build_benchmark_ngrams() -> set[str]:
    ngrams: set[str] = set()

    # ── Standard code benchmarks from HuggingFace ───────────────────────
    hf_sources = [
        ("openai/openai_humaneval",        "test",   ("prompt", "canonical_solution")),
        ("google-research-datasets/mbpp",  "test",   ("text", "code")),
        ("evalplus/humanevalplus",          "test",   ("prompt", "canonical_solution")),
        ("evalplus/mbppplus",               "test",   ("prompt", "canonical_solution")),
        ("bigcode/bigcodebench",            "v0.1.2", ("instruct_prompt", "canonical_solution")),
    ]

    for hf_id, split, fields in hf_sources:
        try:
            ds = load_dataset(hf_id, split=split, trust_remote_code=True)
            for row in ds:
                for f in fields:
                    ngrams.update(get_ngrams(str(row.get(f, ""))))
            print(f"  {hf_id}: {len(ds)} items")
        except Exception as exc:
            print(f"  WARNING: could not load {hf_id}: {exc}")

    # ── LiveCodeBench ────────────────────────────────────────────────────
    try:
        ds = load_dataset(
            "livecodebench/code_generation_lite", split="test", trust_remote_code=True
        )
        for row in ds:
            ngrams.update(get_ngrams(str(row.get("question_content", ""))))
            ngrams.update(get_ngrams(str(row.get("starter_code", ""))))
        print(f"  LiveCodeBench: {len(ds)} items")
    except Exception as exc:
        print(f"  WARNING: could not load LiveCodeBench: {exc}")

    # ── Spring.io guides (GitHub scrape, cached) ─────────────────────────
    guides_cache = BENCH_DIR / "spring_guides.txt"
    if guides_cache.exists():
        ngrams.update(get_ngrams(guides_cache.read_text(encoding="utf-8")))
        print("  Spring.io guides: loaded from cache")
    else:
        print("  Scraping Spring.io guides from GitHub ...")
        try:
            _scrape_spring_guides(guides_cache, ngrams)
        except Exception as exc:
            print(f"  WARNING: Spring guides scrape failed: {exc}")

    print(f"\n  Total benchmark n-grams: {len(ngrams):,}")
    return ngrams


def _scrape_spring_guides(cache_path: Path, ngrams: set[str]) -> None:
    token = os.environ.get("GITHUB_TOKEN", "")
    headers = {"Accept": "application/vnd.github.v3+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    # Get all public repos in spring-guides org
    resp  = requests.get(
        "https://api.github.com/orgs/spring-guides/repos",
        headers=headers,
        params={"per_page": 100, "type": "public"},
        timeout=30,
    )
    repos = resp.json() if resp.ok else []

    texts: list[str] = []
    for repo in repos:
        name = repo.get("name", "")
        for fname in ("README.adoc", "README.md"):
            raw_url = (
                f"https://raw.githubusercontent.com/spring-guides/{name}/main/{fname}"
            )
            try:
                r = requests.get(raw_url, timeout=15)
                if r.ok:
                    texts.append(r.text)
                    ngrams.update(get_ngrams(r.text))
                    break
            except Exception:
                pass

    combined = "\n\n".join(texts)
    cache_path.write_text(combined, encoding="utf-8")
    print(f"  Spring.io guides: scraped {len(repos)} repos → {cache_path}")


def main() -> None:
    print("=" * 70)
    print("  PHASE 6 — Decontamination (10-gram overlap removal)")
    print("=" * 70)

    if not VERIFIED_IN.exists():
        raise FileNotFoundError(
            f"{VERIFIED_IN} not found. Run phase5_verify.py first."
        )

    pairs = [
        json.loads(line)
        for line in VERIFIED_IN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"  Pairs to check: {len(pairs):,}")

    benchmark_ngrams = build_benchmark_ngrams()

    kept    = 0
    dropped = 0

    with open(DECONTAM_OUT, "w", encoding="utf-8") as fout:
        for pair in pairs:
            text        = f"{pair['instruction']} {pair['output']}"
            pair_ngrams = get_ngrams(text)
            if pair_ngrams & benchmark_ngrams:
                dropped += 1
            else:
                fout.write(json.dumps(pair) + "\n")
                kept += 1

    total = kept + dropped
    print(f"\n  Kept:    {kept:,}  ({100*kept/total:.1f}%)")
    print(f"  Dropped: {dropped:,}  ({100*dropped/total:.1f}%)")
    print(f"  Saved to: {DECONTAM_OUT}")
    print("  Next step: python phase7_stratify.py")


if __name__ == "__main__":
    main()
