"""
PART 1 — Data Pipeline for Google Colab
========================================
Loads, filters, cleans, decontaminates, deduplicates, and merges datasets
into a single training-ready JSONL file saved to Google Drive.

OpenCodeInstruct actual schema:
  columns: ['id', 'input', 'output', 'domain', 'generation_algorithm',
            'llm_judgement', 'unit_tests', 'tests_execution_status',
            'average_test_score']

  'input'  = the instruction/prompt
  'output' = the generated code
  'domain' = language tag (e.g. 'java', 'python', 'cpp', etc.)
"""
import json
import subprocess
import sys
import os

# ── Google Drive mount ─────────────────────────────────────────────────
from google.colab import drive
drive.mount('/content/drive')
DRIVE_DIR = '/content/drive/MyDrive/CodingLLM'
os.makedirs(DRIVE_DIR, exist_ok=True)
os.chdir(DRIVE_DIR)
print(f"Working directory: {os.getcwd()}")

# ── Dependency installs ───────────────────────────────────────────────
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                       "datasketch", "datasets", "pandas"])

from datasets import load_dataset, Dataset, concatenate_datasets
import pandas as pd
from datasketch import MinHash, MinHashLSH

print("=" * 70)
print("  PART 1: DATA PIPELINE — JAVA/SPRING BOOT DATASET BUILDER")
print("=" * 70)

# ======================================================================
# STEP 1: Load our existing 82k clean dataset (already translated)
# ======================================================================
print("\n=== STEP 1: Loading your existing 82k clean dataset ===")
clean_path = os.path.join(DRIVE_DIR, 'final_clean_dataset.jsonl')

if os.path.exists(clean_path):
    with open(clean_path) as f:
        current_df = pd.DataFrame([json.loads(l) for l in f])
    print(f"  ✓ Loaded existing dataset: {len(current_df):,} rows")
else:
    print("  ⚠ final_clean_dataset.jsonl not found in Drive/CodingLLM.")
    print("    Upload it to Google Drive > CodingLLM folder first!")
    print("    Continuing without it (OpenCode only)...")
    current_df = pd.DataFrame(columns=['instruction', 'input', 'output'])

# ======================================================================
# STEP 2: Load OpenCodeInstruct (5M rows)
# ======================================================================
print("\n=== STEP 2: Loading nvidia/OpenCodeInstruct ===")
print("  (This takes ~5-10 min to download all 50 shards)")

opencode = load_dataset("nvidia/OpenCodeInstruct", split="train")
print(f"  ✓ Loaded: {len(opencode):,} total examples")
print(f"  Columns: {opencode.column_names}")

# ======================================================================
# STEP 3: Filter for Java using the 'domain' column
# ======================================================================
print("\n=== STEP 3: Filtering for Java (domain-based) ===")

# Quick peek at domains to confirm
sample_df = opencode.select(range(min(50000, len(opencode)))).to_pandas()
print("  Top 10 domains in first 50k rows:")
print(sample_df['domain'].value_counts().head(10).to_string())
del sample_df

# Primary filter: use the 'domain' column (reliable metadata tag)
def is_java(example):
    domain = str(example.get('domain', '')).lower().strip()
    return domain in ('java',)

filtered = opencode.filter(is_java, desc="Filtering Java by domain", num_proc=4)
print(f"\n  ✓ After domain='java' filter: {len(filtered):,} examples")

# Secondary filter: also grab Spring Boot specific examples from other domains
# that might be tagged differently
spring_keywords = ['spring boot', 'springboot', '@autowired', '@restcontroller',
                   '@requestmapping', 'jpa', 'hibernate', '@entity',
                   '@service', '@repository', '@controller']

def is_springboot_extra(example):
    domain = str(example.get('domain', '')).lower().strip()
    if domain == 'java':
        return False  # Already captured above
    text = (str(example.get('input', '')) + ' ' + str(example.get('output', ''))).lower()
    return any(kw in text for kw in spring_keywords)

springboot_extra = opencode.filter(is_springboot_extra, desc="Finding extra Spring Boot", num_proc=4)
print(f"  ✓ Extra Spring Boot from other domains: {len(springboot_extra):,} examples")

# Combine Java + extra Spring Boot
if len(springboot_extra) > 0:
    filtered = concatenate_datasets([filtered, springboot_extra])
    print(f"  ✓ Combined Java + Spring Boot: {len(filtered):,} examples")

# Convert filtered HF dataset to pandas BEFORE freeing memory
# (we need it in Step 4, but we delete opencode here to free ~20GB RAM)
opencode_df_raw = filtered.to_pandas()
del opencode, springboot_extra, filtered
print(f"  ✓ Converted to pandas: {len(opencode_df_raw):,} rows")

# ======================================================================
# STEP 3.5: Load Tool-Use Training Data (CRITICAL FOR AGENT)
# ======================================================================
print("\n=== STEP 3.5: Loading tool-use SFT data (for agent capability) ===")
print("  Without this, the fine-tuned model will lose tool-calling competence!")

import re as _re

try:
    glaive = load_dataset("glaiveai/glaive-function-calling-v2", split="train")
    print(f"  ✓ Loaded Glaive function-calling: {len(glaive):,} examples")

    # Filter for code-relevant tool calls only
    code_tool_keywords = [
        'file', 'read', 'write', 'edit', 'bash', 'shell', 'execute',
        'search', 'grep', 'find', 'code', 'compile', 'run', 'terminal',
        'directory', 'list', 'create', 'delete', 'python', 'java',
    ]

    def is_code_tool(example):
        system = str(example.get('system', '')).lower()
        chat = str(example.get('chat', '')).lower()
        text = system + ' ' + chat
        return any(kw in text for kw in code_tool_keywords)

    glaive_filtered = glaive.filter(is_code_tool, desc="Filtering code tools")
    print(f"  ✓ Code-relevant tool calls: {len(glaive_filtered):,} examples")

    # Parse Glaive's format into our {instruction, input, output} schema
    # Glaive format:
    #   system: "You have access to the following functions: ..."
    #   chat: "USER: do something\nASSISTANT: <functioncall> ...\nFUNCTION RESPONSE: ...\nASSISTANT: Here is the result..."
    def parse_glaive_row(row):
        system = str(row.get('system', ''))
        chat = str(row.get('chat', ''))

        # Extract the user message
        user_match = _re.search(r'USER:\s*(.*?)(?=\nASSISTANT:|\Z)', chat, _re.DOTALL)
        user_msg = user_match.group(1).strip() if user_match else ''

        # Extract the full assistant response (including function calls and final answer)
        assistant_parts = _re.findall(
            r'ASSISTANT:\s*(.*?)(?=\nUSER:|\nFUNCTION RESPONSE:|\Z)', chat, _re.DOTALL
        )
        assistant_msg = '\n'.join(part.strip() for part in assistant_parts if part.strip())

        if not user_msg or not assistant_msg:
            return None

        # Include tool definitions in the instruction so model learns the format
        instruction = f"{system}\n\nUser request: {user_msg}" if system else user_msg

        return {
            'instruction': instruction,
            'input': '',
            'output': assistant_msg,
        }

    tool_rows = []
    for row in glaive_filtered:
        parsed = parse_glaive_row(row)
        if parsed:
            tool_rows.append(parsed)

    tool_df = pd.DataFrame(tool_rows)
    print(f"  ✓ Parsed tool-use examples: {len(tool_df):,} rows")

    del glaive, glaive_filtered

except Exception as e:
    print(f"  ⚠ Could not load Glaive dataset: {e}")
    print("    Continuing without tool-use data (agent may not work well)")
    tool_df = pd.DataFrame(columns=['instruction', 'input', 'output'])

# ======================================================================
# STEP 4: Standardize to {instruction, input, output} format
# ======================================================================
print("\n=== STEP 4: Standardizing OpenCode format ===")
print("  OpenCode schema: 'input' → instruction, 'output' → output")

# OpenCodeInstruct uses 'input' for the prompt and 'output' for the code
opencode_df = pd.DataFrame({
    'instruction': opencode_df_raw['input'].fillna(''),   # prompt/instruction
    'input':       '',                                      # no prefix code (generation)
    'output':      opencode_df_raw['output'].fillna(''),   # the generated code
})
del opencode_df_raw

# Remove empty rows (no instruction or no output)
before = len(opencode_df)
opencode_df = opencode_df[
    (opencode_df['instruction'].str.strip() != '') &
    (opencode_df['output'].str.strip() != '')
].reset_index(drop=True)
print(f"  Removed {before - len(opencode_df):,} empty rows")
print(f"  ✓ Standardized: {len(opencode_df):,} rows")

# ======================================================================
# STEP 5: Decontamination (10-gram overlap vs HumanEval + MBPP)
# ======================================================================
print("\n=== STEP 5: Decontamination (10-gram overlap removal) ===")

def get_ngrams(text: str, n: int = 10) -> set:
    """Generate set of n-gram strings from text."""
    tokens = text.lower().split()
    if len(tokens) < n:
        return set()
    return {" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)}

benchmark_ngrams = set()

try:
    print("  Loading HumanEval...")
    humaneval = load_dataset("openai/openai_humaneval", split="test")
    for row in humaneval:
        benchmark_ngrams.update(get_ngrams(row.get('prompt', '')))
        benchmark_ngrams.update(get_ngrams(row.get('canonical_solution', '')))
    print(f"    ✓ HumanEval: {len(humaneval)} problems")
except Exception as e:
    print(f"    ⚠ Could not load HumanEval: {e}")

try:
    print("  Loading MBPP...")
    mbpp = load_dataset("google-research-datasets/mbpp", split="test")
    for row in mbpp:
        benchmark_ngrams.update(get_ngrams(row.get('text', '')))
        benchmark_ngrams.update(get_ngrams(row.get('code', '')))
    print(f"    ✓ MBPP: {len(mbpp)} problems")
except Exception as e:
    print(f"    ⚠ Could not load MBPP: {e}")

print(f"  Total benchmark n-grams: {len(benchmark_ngrams):,}")

def is_contaminated(row) -> bool:
    text = f"{row['instruction']} {row['output']}"
    example_ngrams = get_ngrams(text)
    return bool(example_ngrams & benchmark_ngrams)

before_decontam = len(opencode_df)
contaminated_mask = opencode_df.apply(is_contaminated, axis=1)
opencode_df = opencode_df[~contaminated_mask].reset_index(drop=True)
removed = before_decontam - len(opencode_df)
print(f"  Removed {removed:,} contaminated examples")
print(f"  ✓ After decontamination: {len(opencode_df):,} rows")

# ======================================================================
# STEP 6: Near-deduplication (MinHash + LSH)
# ======================================================================
print("\n=== STEP 6: Near-deduplication (MinHash + LSH, threshold=0.85) ===")

def get_hash(text: str, num_perm: int = 128) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    for token in text.lower().split():
        mh.update(token.encode('utf8'))
    return mh

lsh = MinHashLSH(threshold=0.85, num_perm=128)
deduplicated_indices = []
total = len(opencode_df)

for idx in range(total):
    if idx % 10000 == 0:
        print(f"  Progress: {idx:,}/{total:,} ({100*idx/total:.1f}%)")
    row = opencode_df.iloc[idx]
    text = f"{row['instruction']} {row['output']}"
    mh = get_hash(text)

    if not lsh.query(mh):
        lsh.insert(f"idx_{idx}", mh)
        deduplicated_indices.append(idx)

before_dedup = len(opencode_df)
opencode_df = opencode_df.iloc[deduplicated_indices].reset_index(drop=True)
removed_dedup = before_dedup - len(opencode_df)
print(f"  Removed {removed_dedup:,} near-duplicates (Jaccard > 0.85)")
print(f"  ✓ After deduplication: {len(opencode_df):,} rows")

del lsh

# ======================================================================
# STEP 7: Merge ALL datasets (code + tool-use)
# ======================================================================
print("\n=== STEP 7: Merging datasets (code + tool-use) ===")
print(f"  Sources:")
print(f"    • final_clean (completion):  {len(current_df):,}")
print(f"    • OpenCodeInstruct (gen):     {len(opencode_df):,}")
print(f"    • Glaive tool-use:            {len(tool_df):,}")

merged_df = pd.concat([current_df, opencode_df, tool_df], ignore_index=True)
print(f"  Combined: {len(merged_df):,} rows")

# Cross-dataset exact dedup
before_final = len(merged_df)
merged_df = merged_df.drop_duplicates(subset=['instruction', 'output']).reset_index(drop=True)
removed_final = before_final - len(merged_df)
print(f"  Removed {removed_final:,} cross-dataset duplicates")

# Shuffle with fixed seed for reproducibility
merged_df = merged_df.sample(frac=1, random_state=42).reset_index(drop=True)
print(f"  ✓ Final dataset: {len(merged_df):,} rows (shuffled)")

# Report the mix ratio
tool_ratio = 100 * len(tool_df) / len(merged_df) if len(merged_df) > 0 else 0
print(f"  Tool-use mix ratio: {tool_ratio:.1f}% (target: 10-15%)")

# ======================================================================
# STEP 8: Save to Google Drive
# ======================================================================
print("\n=== STEP 8: Saving to Google Drive ===")
final_dataset = Dataset.from_pandas(merged_df)
output_path = os.path.join(DRIVE_DIR, "final_augmented_dataset.jsonl")
final_dataset.to_json(output_path)

print(f"\n{'='*70}")
print(f"  ✅ DONE! Dataset saved to Google Drive:")
print(f"     {output_path}")
print(f"{'='*70}")
print(f"\n  📊 Breakdown:")
print(f"     From final_clean (completion + translated): {len(current_df):,}")
print(f"     From OpenCodeInstruct (generation):         {len(opencode_df):,}")
print(f"     From Glaive (tool-use/function calling):    {len(tool_df):,}")
print(f"     Final merged + deduped:                     {len(merged_df):,}")
print(f"     Tool-use mix ratio:                         {tool_ratio:.1f}%")
print(f"\n  Your dataset now has THREE capabilities:")
print(f"     ✓ Code Completion (autocomplete) from 82k Fuleee+VBS2004")
print(f"     ✓ Code Generation (text→code) from OpenCodeInstruct")
print(f"     ✓ Tool Calling (function calls) from Glaive")
print(f"\n  Next step: Run train.py (Part 2)")
