# Run: python phase8_report.py
# Depends on: phase7_stratify.py (data/springboot_v2.jsonl, data/springboot_v2_eval.jsonl)
# Requires: nothing beyond stdlib

import json
from collections import Counter
from pathlib import Path

BASE_DIR  = Path(__file__).parent
DATA_DIR  = BASE_DIR / "data"

TRAIN_OUT    = DATA_DIR / "springboot_v2.jsonl"
EVAL_OUT     = DATA_DIR / "springboot_v2_eval.jsonl"
REPORT_OUT   = DATA_DIR / "REPORT.md"

CHUNKS_RAW   = DATA_DIR / "chunks_raw.jsonl"
CHUNKS_DEDUP = DATA_DIR / "chunks_deduped.jsonl"
PAIRS_SYNTH  = DATA_DIR / "instruction_pairs.jsonl"
VERIFIED_IN  = DATA_DIR / "verified_pairs.jsonl"
DECONTAM_IN  = DATA_DIR / "decontaminated.jsonl"
SOURCES_PATH = DATA_DIR / "sources.jsonl"


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        return sum(1 for l in path.open(encoding="utf-8") if l.strip())
    except Exception:
        return 0


SPRING_DOMAINS = {
    "web":      ["@RestController", "@Controller", "@GetMapping", "@PostMapping",
                 "@PutMapping", "@DeleteMapping", "@RequestMapping", "ResponseEntity"],
    "data_jpa": ["@Entity", "@Repository", "JpaRepository", "CrudRepository",
                 "@Column", "@OneToMany", "@ManyToOne", "@Table", "@Id"],
    "security": ["@EnableWebSecurity", "SecurityFilterChain", "UserDetailsService",
                 "PasswordEncoder", "HttpSecurity", "@PreAuthorize"],
    "config":   ["@Configuration", "@Bean", "@ConfigurationProperties",
                 "application.yml", "application.properties", "pom.xml"],
    "service":  ["@Service", "@Component", "@Transactional"],
    "test":     ["@SpringBootTest", "@WebMvcTest", "MockMvc", "@MockBean"],
}


def classify_domains(code: str) -> list[str]:
    found = [d for d, kws in SPRING_DOMAINS.items()
             if any(kw.lower() in code.lower() for kw in kws)]
    return found or ["other"]


def score_histogram(scores: list[float], n_buckets: int = 8) -> str:
    if not scores:
        return "  (no data)"
    lo, hi = min(scores), max(scores)
    if lo == hi:
        return f"  all values = {lo:.3f}"
    bsize   = (hi - lo) / n_buckets
    buckets = [0] * n_buckets
    for v in scores:
        buckets[min(int((v - lo) / bsize), n_buckets - 1)] += 1
    max_b = max(buckets)
    rows  = []
    for i, cnt in enumerate(buckets):
        lo_b = lo + i * bsize
        hi_b = lo_b + bsize
        bar  = "█" * int(cnt / max_b * 25)
        rows.append(f"  [{lo_b:.2f}–{hi_b:.2f}] {bar} {cnt}")
    return "\n".join(rows)


def compile_rate_from_verified(path: Path) -> str:
    if not path.exists():
        return "n/a"
    counts: Counter = Counter()
    for line in path.open(encoding="utf-8"):
        try:
            v = json.loads(line)["metadata"].get("verified", "unknown")
            counts[v] += 1
        except Exception:
            pass
    total = sum(counts.values())
    if total == 0:
        return "n/a"
    pass_n = counts["verified"] + counts["soft_verified"] + counts["repaired"]
    return f"{pass_n/total:.1%} ({counts['verified']} hard / {counts['soft_verified']} soft / {counts['repaired']} repaired)"


def main() -> None:
    print("=" * 70)
    print("  PHASE 8 — Report Generation")
    print("=" * 70)

    if not TRAIN_OUT.exists():
        raise FileNotFoundError(
            f"{TRAIN_OUT} not found. Run phase7_stratify.py first."
        )

    train_pairs = [
        json.loads(l) for l in TRAIN_OUT.read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    eval_pairs = [
        json.loads(l) for l in EVAL_OUT.read_text(encoding="utf-8").splitlines() if l.strip()
    ] if EVAL_OUT.exists() else []

    all_pairs = train_pairs + eval_pairs

    # Pipeline counts
    n_raw      = count_lines(CHUNKS_RAW)
    n_dedup    = count_lines(CHUNKS_DEDUP)
    n_synth    = count_lines(PAIRS_SYNTH)
    n_verified = count_lines(VERIFIED_IN)
    n_decontam = count_lines(DECONTAM_IN)
    compile_rate = compile_rate_from_verified(VERIFIED_IN)

    # Repo + license stats
    repo_meta: dict[str, dict] = {}
    if SOURCES_PATH.exists():
        for line in SOURCES_PATH.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                repo_meta[r["full_name"]] = r
            except Exception:
                pass

    repo_counts:     Counter = Counter()
    license_counts:  Counter = Counter()
    for pair in all_pairs:
        repo = pair["metadata"].get("source_repo", "?")
        repo_counts[repo] += 1
        lic = repo_meta.get(repo, {}).get("license", "unknown")
        license_counts[lic] += 1

    # Domain coverage
    domain_counts: Counter = Counter()
    for pair in all_pairs:
        for d in classify_domains(pair["output"]):
            domain_counts[d] += 1

    # Quality distribution (training set only)
    scores = [p["metadata"].get("quality_score", 0.0) for p in train_pairs]

    # Verification breakdown (training + eval)
    verify_counts: Counter = Counter(
        p["metadata"].get("verified", "unknown") for p in all_pairs
    )

    # ── Build report ────────────────────────────────────────────────────
    lines = [
        "# Spring Boot Dataset v2 — Pipeline Report",
        "",
        "## Pipeline Statistics",
        "",
        "| Stage | Count |",
        "|---|---:|",
        f"| Raw chunks extracted            | {n_raw:,} |",
        f"| After deduplication             | {n_dedup:,} |",
        f"| After instruction synthesis     | {n_synth:,} |",
        f"| After compilation verification  | {n_verified:,} |",
        f"| After decontamination           | {n_decontam:,} |",
        f"| **Training set (top 70%)**      | **{len(train_pairs):,}** |",
        f"| **Eval set (next 20%)**         | **{len(eval_pairs):,}** |",
        "",
        f"**Compile pass rate:** {compile_rate}",
        "",
        "## License Distribution",
        "",
    ]
    for lic, cnt in license_counts.most_common():
        pct = 100 * cnt / len(all_pairs) if all_pairs else 0
        lines.append(f"- `{lic}`: {cnt:,} examples ({pct:.1f}%)")

    lines += [
        "",
        "## Top 20 Contributing Repositories",
        "",
        "| Repository | Stars | Examples |",
        "|---|---:|---:|",
    ]
    for repo, cnt in repo_counts.most_common(20):
        stars = repo_meta.get(repo, {}).get("stars", "?")
        lines.append(f"| `{repo}` | {stars} | {cnt} |")

    lines += [
        "",
        "## Spring Boot Domain Coverage",
        "",
        "| Domain | Examples | % of total |",
        "|---|---:|---:|",
    ]
    total_d = sum(domain_counts.values()) or 1
    for domain, cnt in sorted(domain_counts.items(), key=lambda x: -x[1]):
        lines.append(f"| {domain} | {cnt:,} | {100*cnt/total_d:.1f}% |")

    lines += [
        "",
        "## Verification Breakdown",
        "",
        "| Status | Count |",
        "|---|---:|",
    ]
    for status, cnt in verify_counts.most_common():
        lines.append(f"| {status} | {cnt:,} |")

    lines += [
        "",
        "## Quality Score Distribution (training set)",
        "",
        "```",
        score_histogram(scores),
        "```",
        "",
        "---",
        "_Generated by phase8\\_report.py_",
    ]

    REPORT_OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Report written → {REPORT_OUT}")
    print(f"\n  PIPELINE COMPLETE")
    print(f"  Training : {len(train_pairs):,} examples → {TRAIN_OUT.name}")
    print(f"  Eval     : {len(eval_pairs):,} examples  → {EVAL_OUT.name}")
    print(f"  Report   : {REPORT_OUT.name}")


if __name__ == "__main__":
    main()
