import re
import pandas as pd
from datasets import load_dataset, Dataset

# ============================================================
# STEP 1: Load & Translate Fuleee (81,085 rows)
# ============================================================
print("=== 1. LOADING & TRANSLATING FULEEE DATASET ===")
ds1 = load_dataset("Fuleee/springboot-code-completion-dataset")
df1 = ds1['train'].to_pandas()

translation_map = {
    "请完成以下Java代码": "Please complete the following Java code:",
    "请在Spring Boot框架中完成以下Java代码": "Please complete the following Java code in the Spring Boot framework:",
    "请完成以下Spring Boot application配置": "Please complete the following Spring Boot application configuration:"
}
df1['instruction'] = df1['instruction'].replace(translation_map)
df1 = df1[['instruction', 'input', 'output']]
print(f"Fuleee ready: {len(df1)} rows")


# ============================================================
# STEP 2: Load & FIX VBS2004 (1,479 malformatted rows)
# ============================================================
print("\n=== 2. LOADING & FIXING VBS2004 DATASET ===")
ds2 = load_dataset("VBS2004/Springboot")
df2 = ds2['train'].to_pandas()
df2 = df2.rename(columns={'INSTRUCTION': 'instruction', 'OUTPUT': 'output'})
df2['input'] = ""

def fix_malformatted_row(instruction: str) -> str:
    """
    Detects rows where the instruction contains 'System: ... User: ...' as
    literal text and extracts only the clean user request.
    """
    if not instruction.startswith("System:"):
        return instruction  # Already clean, no change needed

    # Try to extract everything after "User: :" or "User: "
    user_match = re.search(r'User:\s*:?\s*(.*)', instruction, re.DOTALL)
    if user_match:
        return user_match.group(1).strip()
    
    # Fallback: strip the System: line and return the rest
    lines = instruction.split('\n')
    non_system_lines = [l for l in lines if not l.startswith("System:")]
    return '\n'.join(non_system_lines).strip()

before = df2['instruction'].str.startswith("System:").sum()
df2['instruction'] = df2['instruction'].apply(fix_malformatted_row)
after = df2['instruction'].str.startswith("System:").sum()
print(f"Fixed {before - after} malformatted rows (remaining: {after})")

df2 = df2[['instruction', 'input', 'output']]
print(f"VBS2004 ready: {len(df2)} rows")


# ============================================================
# STEP 3: Mix & Shuffle
# ============================================================
print("\n=== 3. MIXING & SHUFFLING ===")
mixed_df = pd.concat([df1, df2], ignore_index=True)
mixed_df = mixed_df.sample(frac=1, random_state=42).reset_index(drop=True)
print(f"Combined: {len(mixed_df)} rows")


# ============================================================
# STEP 4: Decontamination — 10-gram overlap removal
# ============================================================
print("\n=== 4. DECONTAMINATION (10-gram overlap removal) ===")

def get_ngrams(text: str, n: int = 10) -> set:
    """Generate a set of n-gram strings from a given text."""
    tokens = text.lower().split()
    if len(tokens) < n:
        return set()
    return {" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)}

# Download benchmark prompts from evalplus (HumanEval & MBPP)
print("Downloading HumanEval benchmark prompts for decontamination...")
benchmark_ngrams = set()

try:
    humaneval = load_dataset("openai/openai_humaneval", split="test", trust_remote_code=True)
    for row in humaneval:
        benchmark_ngrams.update(get_ngrams(row.get('prompt', '')))
        benchmark_ngrams.update(get_ngrams(row.get('canonical_solution', '')))
    print(f"  HumanEval loaded: {len(humaneval)} problems")
except Exception as e:
    print(f"  Warning: Could not load HumanEval ({e}). Continuing with MBPP only.")

try:
    mbpp = load_dataset("google-research-datasets/mbpp", split="test", trust_remote_code=True)
    for row in mbpp:
        benchmark_ngrams.update(get_ngrams(row.get('text', '')))
        benchmark_ngrams.update(get_ngrams(row.get('code', '')))
    print(f"  MBPP loaded: {len(mbpp)} problems")
except Exception as e:
    print(f"  Warning: Could not load MBPP ({e}).")

print(f"Total benchmark n-grams to check against: {len(benchmark_ngrams):,}")

def is_contaminated(row) -> bool:
    """Returns True if this training example overlaps with a benchmark."""
    text = f"{row['instruction']} {row['input']} {row['output']}"
    example_ngrams = get_ngrams(text)
    return bool(example_ngrams & benchmark_ngrams)

before_decontam = len(mixed_df)
contaminated_mask = mixed_df.apply(is_contaminated, axis=1)
mixed_df = mixed_df[~contaminated_mask].reset_index(drop=True)
removed = before_decontam - len(mixed_df)
print(f"Removed {removed} contaminated examples.")
print(f"Clean dataset size: {len(mixed_df)} rows")


# ============================================================
# STEP 5: Save Final Dataset
# ============================================================
print("\n=== 5. SAVING FINAL CLEAN DATASET ===")
final_dataset = Dataset.from_pandas(mixed_df)
output_path = "final_clean_dataset.jsonl"
final_dataset.to_json(output_path)

print(f"\n✅ Done! Final clean dataset saved as: {output_path}")
print(f"Total ready-to-train examples: {len(mixed_df)}")