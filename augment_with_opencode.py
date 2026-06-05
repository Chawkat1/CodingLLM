"""
Build final_augmented_dataset.jsonl from three sources:
  1. final_clean_dataset.jsonl  — 82k Spring Boot completion + translated Chinese data
  2. nvidia/OpenCodeInstruct    — 5M rows, filtered to Java/Spring Boot (text->code)
  3. glaiveai/glaive-function-calling-v2 — tool-use SFT data (critical for agent)

Run after data.py:
  python augment_with_opencode.py

Configuration (edit before running):
  MINHASH_THRESHOLD  Jaccard similarity for near-dedup (default 0.85).
                     To test 0.80 vs 0.85, run on a 5k sample first and inspect
                     the sidecar file dropped_quality.jsonl for false positives.
  MAX_OPENCODE_ROWS  Stop streaming OpenCodeInstruct after collecting this many rows.

Sidecar outputs:
  dropped_quality.jsonl  — every example dropped by length or parse filter.
                           Inspect ~50 random lines after running to calibrate.
"""
import json
import re
from pathlib import Path

import pandas as pd
from datasketch import MinHash, MinHashLSH
from datasets import load_dataset, Dataset

BASE_DIR = Path(__file__).parent

# ── Configuration ──────────────────────────────────────────────────────────
MINHASH_THRESHOLD = 0.85    # Jaccard threshold. Lower = more aggressive dedup.
MAX_OPENCODE_ROWS = 80_000  # Stop streaming after collecting this many Java rows.
MIN_OUTPUT_CHARS  = 50      # Drop outputs shorter than this.
MAX_OUTPUT_CHARS  = 6_000   # Drop outputs longer than this (~1500 tokens).
# ──────────────────────────────────────────────────────────────────────────

# ── Tree-sitter setup (optional — degrades gracefully if missing) ──────────
try:
    import tree_sitter_java as _tsjava
    from tree_sitter import Language as _TSLang, Parser as _TSParser
    _ts_parser = _TSParser(_TSLang(_tsjava.language()))
    _TS_AVAILABLE = True
    print("tree-sitter-java loaded — Java parse checking enabled.")
except ImportError:
    _TS_AVAILABLE = False
    print("tree-sitter-java not found — parse check skipped (pip install tree-sitter tree-sitter-java).")

_JAVA_FENCE = re.compile(r"```(?:java)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

print("=" * 70)
print("  DATASET BUILDER — Java/Spring Boot + Tool-Use")
print(f"  MinHash threshold : {MINHASH_THRESHOLD}")
print(f"  Max OpenCode rows : {MAX_OPENCODE_ROWS:,}")
print(f"  Output length     : {MIN_OUTPUT_CHARS}–{MAX_OUTPUT_CHARS} chars")
print("=" * 70)

# ============================================================
# STEP 1: Load current clean dataset
# ============================================================
print("\n=== STEP 1: Loading final_clean_dataset.jsonl ===")
clean_path = BASE_DIR / "final_clean_dataset.jsonl"

if not clean_path.exists():
    raise FileNotFoundError(f"{clean_path} not found. Run data.py first.")

with open(clean_path) as f:
    current_df = pd.DataFrame([json.loads(l) for l in f])
print(f"  Loaded: {len(current_df):,} rows")

# ============================================================
# STEP 2: Stream OpenCodeInstruct — only keep Java/Spring Boot
# ============================================================
print("\n=== STEP 2: Streaming nvidia/OpenCodeInstruct (no full download) ===")
print(f"  Collecting up to {MAX_OPENCODE_ROWS:,} Java/Spring Boot rows then stopping.")

spring_keywords = [
    "spring boot", "springboot", "@autowired", "@restcontroller",
    "@requestmapping", "jpa", "hibernate", "@entity",
    "@service", "@repository", "@controller",
]

opencode_stream = load_dataset("nvidia/OpenCodeInstruct", split="train", streaming=True)
opencode_rows   = []
scanned         = 0

for ex in opencode_stream:
    scanned += 1
    domain = str(ex.get("domain", "")).lower().strip()
    instr  = str(ex.get("input",  "")).strip()
    out    = str(ex.get("output", "")).strip()

    if not instr or not out:
        continue

    is_java   = domain == "java"
    is_spring = not is_java and any(kw in (instr + " " + out).lower() for kw in spring_keywords)

    if is_java or is_spring:
        opencode_rows.append({"instruction": instr, "input": "", "output": out})

    if scanned % 100_000 == 0:
        print(f"  scanned {scanned:,}  |  collected {len(opencode_rows):,}")

    if len(opencode_rows) >= MAX_OPENCODE_ROWS:
        print(f"  Reached {MAX_OPENCODE_ROWS:,} rows — stopping early.")
        break

del opencode_stream
print(f"  Scanned {scanned:,} total rows, kept {len(opencode_rows):,} Java/Spring Boot rows")

opencode_df = pd.DataFrame(opencode_rows)
del opencode_rows
print(f"  OpenCode DataFrame: {len(opencode_df):,} rows")

# ============================================================
# STEP 3: Load Glaive tool-use data (agent capability)
# ============================================================
print("\n=== STEP 3: Loading Glaive function-calling data ===")
print("  Without this the fine-tuned model loses tool-calling ability.")

code_tool_keywords = [
    "file", "read", "write", "edit", "bash", "shell", "execute",
    "search", "grep", "find", "code", "compile", "run", "terminal",
    "directory", "list", "create", "delete", "python", "java",
]

def _parse_glaive_row(row):
    system = str(row.get("system", ""))
    chat   = str(row.get("chat",   ""))

    user_match = re.search(r"USER:\s*(.*?)(?=\nASSISTANT:|\Z)", chat, re.DOTALL)
    user_msg   = user_match.group(1).strip() if user_match else ""

    assistant_parts = re.findall(
        r"ASSISTANT:\s*(.*?)(?=\nUSER:|\nFUNCTION RESPONSE:|\Z)", chat, re.DOTALL
    )
    assistant_msg = "\n".join(p.strip() for p in assistant_parts if p.strip())

    if not user_msg or not assistant_msg:
        return None

    instruction = f"{system}\n\nUser request: {user_msg}" if system else user_msg
    return {"instruction": instruction, "input": "", "output": assistant_msg}

try:
    glaive = load_dataset("glaiveai/glaive-function-calling-v2", split="train")
    print(f"  Loaded: {len(glaive):,} examples")

    glaive_filtered = glaive.filter(
        lambda ex: any(
            kw in (str(ex.get("system", "")) + " " + str(ex.get("chat", ""))).lower()
            for kw in code_tool_keywords
        ),
        desc="Filtering code-relevant tool calls",
    )
    print(f"  Code-relevant: {len(glaive_filtered):,}")

    tool_rows = [r for ex in glaive_filtered if (r := _parse_glaive_row(ex)) is not None]
    tool_df   = pd.DataFrame(tool_rows)
    print(f"  Parsed: {len(tool_df):,} tool-use examples")
    del glaive, glaive_filtered

except Exception as e:
    print(f"  Could not load Glaive: {e}")
    print("  Continuing without tool-use data (agent capability will be limited).")
    tool_df = pd.DataFrame(columns=["instruction", "input", "output"])

# ============================================================
# STEP 4: Decontamination (10-gram overlap vs HumanEval + MBPP)
# ============================================================
print("\n=== STEP 4: Decontamination (10-gram overlap removal) ===")

def get_ngrams(text: str, n: int = 10) -> set:
    tokens = text.lower().split()
    if len(tokens) < n:
        return set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}

benchmark_ngrams: set = set()

for name, hf_id, split, fields in [
    ("HumanEval", "openai/openai_humaneval",          "test", ("prompt", "canonical_solution")),
    ("MBPP",      "google-research-datasets/mbpp",    "test", ("text",   "code")),
]:
    try:
        ds = load_dataset(hf_id, split=split)
        for row in ds:
            for f in fields:
                benchmark_ngrams.update(get_ngrams(row.get(f, "")))
        print(f"  {name}: {len(ds)} problems loaded")
    except Exception as e:
        print(f"  Could not load {name}: {e}")

print(f"  Total benchmark n-grams: {len(benchmark_ngrams):,}")

def is_contaminated(row) -> bool:
    text = f"{row['instruction']} {row['output']}"
    return bool(get_ngrams(text) & benchmark_ngrams)

before      = len(opencode_df)
opencode_df = opencode_df[~opencode_df.apply(is_contaminated, axis=1)].reset_index(drop=True)
print(f"  Removed {before - len(opencode_df):,} contaminated OpenCode examples")

# ============================================================
# STEP 5: Near-deduplication (MinHash + LSH)
# ============================================================
print(f"\n=== STEP 5: Near-deduplication (MinHash + LSH, threshold={MINHASH_THRESHOLD}) ===")

def make_minhash(text: str, num_perm: int = 128) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    for token in text.lower().split():
        mh.update(token.encode("utf8"))
    return mh

lsh          = MinHashLSH(threshold=MINHASH_THRESHOLD, num_perm=128)
keep_indices = []
total        = len(opencode_df)

for idx in range(total):
    if idx % 20_000 == 0:
        print(f"  {idx:,}/{total:,} ({100 * idx // total}%)")
    row  = opencode_df.iloc[idx]
    text = f"{row['instruction']} {row['output']}"
    mh   = make_minhash(text)
    if not lsh.query(mh):
        lsh.insert(f"i{idx}", mh)
        keep_indices.append(idx)

del lsh
before      = len(opencode_df)
opencode_df = opencode_df.iloc[keep_indices].reset_index(drop=True)
print(f"  Removed {before - len(opencode_df):,} near-duplicates")
print(f"  OpenCode after dedup: {len(opencode_df):,} rows")

# ============================================================
# STEP 6: Quality filter — length + Java parse check
# Applies only to OpenCode rows (clean and tool data are already curated).
# Drops are logged to dropped_quality.jsonl for post-run inspection.
# ============================================================
print("\n=== STEP 6: Quality filtering (length + Java parse check) ===")

sidecar_path = BASE_DIR / "dropped_quality.jsonl"
n_dropped_length = 0
n_dropped_parse  = 0
keep_quality     = []

def _java_blocks_all_fail(text: str) -> bool:
    """True only when every fenced Java block in text has parse errors."""
    if not _TS_AVAILABLE:
        return False
    blocks = _JAVA_FENCE.findall(text)
    if not blocks:
        return False  # no fenced Java blocks — don't drop on this criterion
    for block in blocks:
        tree = _ts_parser.parse(block.encode("utf-8"))
        if not tree.root_node.has_error:
            return False  # at least one block parsed cleanly — keep
    return True  # every block had errors

with open(sidecar_path, "w", encoding="utf-8") as sidecar:
    for idx, row in opencode_df.iterrows():
        out = str(row["output"])

        if len(out) < MIN_OUTPUT_CHARS or len(out) > MAX_OUTPUT_CHARS:
            reason = "too_short" if len(out) < MIN_OUTPUT_CHARS else "too_long"
            sidecar.write(json.dumps({"reason": reason, "len": len(out), **row.to_dict()}) + "\n")
            n_dropped_length += 1
            continue

        if _java_blocks_all_fail(out):
            sidecar.write(json.dumps({"reason": "parse_fail", **row.to_dict()}) + "\n")
            n_dropped_parse += 1
            continue

        keep_quality.append(idx)

before      = len(opencode_df)
opencode_df = opencode_df.loc[keep_quality].reset_index(drop=True)
n_dropped   = before - len(opencode_df)
print(f"  Dropped {n_dropped_length:,} by length, {n_dropped_parse:,} by parse check ({n_dropped:,} total)")
print(f"  OpenCode after quality filter: {len(opencode_df):,} rows")
print(f"  All {n_dropped:,} dropped examples logged to: {sidecar_path}")
if n_dropped > 0:
    print(f"  -> Inspect ~50 random lines in that file to validate filter calibration.")

# ============================================================
# STEP 7: Merge all three sources
# ============================================================
print("\n=== STEP 7: Merging all sources ===")
print(f"  final_clean  : {len(current_df):,}")
print(f"  OpenCode     : {len(opencode_df):,}")
print(f"  Glaive tools : {len(tool_df):,}")

merged_df = pd.concat([current_df, opencode_df, tool_df], ignore_index=True)
print(f"  Combined: {len(merged_df):,}")

before    = len(merged_df)
merged_df = merged_df.drop_duplicates(subset=["instruction", "output"]).reset_index(drop=True)
print(f"  Removed {before - len(merged_df):,} cross-dataset duplicates")

merged_df  = merged_df.sample(frac=1, random_state=42).reset_index(drop=True)
tool_ratio = 100 * len(tool_df) / len(merged_df) if len(merged_df) > 0 else 0
print(f"  Tool-use mix: {tool_ratio:.1f}% (target 10–15%)")

# ============================================================
# STEP 8: Save
# ============================================================
print("\n=== STEP 8: Saving ===")
output_path = str(BASE_DIR / "final_augmented_dataset.jsonl")
Dataset.from_pandas(merged_df[["instruction", "input", "output"]]).to_json(output_path)

print(f"\n{'=' * 70}")
print(f"  Done! Saved: {output_path}")
print(f"{'=' * 70}")
print(f"\n  Breakdown:")
print(f"    final_clean (completion):   {len(current_df):,}")
print(f"    OpenCode (generation):      {len(opencode_df):,}")
print(f"    Glaive (tool-use):          {len(tool_df):,}")
print(f"    Final merged + deduped:     {len(merged_df):,}")
print(f"    Tool-use mix ratio:         {tool_ratio:.1f}%")
print(f"\n  Inspect quality drops : dropped_quality.jsonl")
print(f"  Next step             : python train.py")
