"""
Local Export Script — RTX 5080 16GB (Windows native)
=====================================================
Merges QDoRA adapters, quantizes to GGUF Q4_K_M, and generates the Ollama Modelfile.

Run after train.py completes:
  python export.py

SETUP (same as train.py — run once):
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
  pip install "unsloth[windows-cuda]" trl peft transformers bitsandbytes datasets accelerate
"""
import os
import json
from pathlib import Path

import torch
from datasets import load_dataset
from unsloth import FastLanguageModel

print("=" * 70)
print("  LOCAL EXPORT — MERGE + GGUF + OLLAMA MODELFILE")
print("=" * 70)

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent
BEST_MODEL   = str(BASE_DIR / "best_model")
MERGED_PATH  = str(BASE_DIR / "merged_bf16")
GGUF_PATH    = str(BASE_DIR / "springboot-coder-q4km")
TEST_PATH    = str(BASE_DIR / "test_dataset.jsonl")
MODELFILE    = str(BASE_DIR / "Modelfile")

MAX_SEQ_LENGTH = 2048

if not os.path.exists(BEST_MODEL):
    raise FileNotFoundError(
        f"{BEST_MODEL} not found. Run train.py first."
    )

# ── Step 1: Load trained model ─────────────────────────────────────────
print(f"\n=== STEP 1: Loading trained model from {BEST_MODEL} ===")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BEST_MODEL,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
)
print("  Model loaded.")

# ── Step 2: Smoke test ─────────────────────────────────────────────────
print("\n=== STEP 2: Smoke test (3 prompts) ===")

FastLanguageModel.for_inference(model)

prompts = [
    "Write a Spring Boot REST controller for managing users with CRUD operations.",
    "Create a Spring Boot JPA entity for a Product with id, name, price, and category.",
    "Write a Spring Boot service that reads a file and calls a FileReadTool.",
]

for i, prompt in enumerate(prompts):
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to("cuda")

    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs,
            max_new_tokens=300,
            temperature=0.1,
            top_p=0.95,
            repetition_penalty=1.05,
            do_sample=True,
        )

    generated = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)
    print(f"\n  [{i+1}] {prompt[:65]}...")
    print(f"  {generated[:250]}...")

# ── Step 3: Evaluate on test set ───────────────────────────────────────
print("\n=== STEP 3: Test set evaluation (100 samples) ===")

if os.path.exists(TEST_PATH):
    test_dataset = load_dataset("json", data_files=TEST_PATH, split="train")
    total_eval = min(100, len(test_dataset))
    correct = 0

    for i in range(total_eval):
        ex = test_dataset[i]
        user_content = (
            f"{ex['instruction']}\n\n{ex['input']}"
            if ex.get("input") and ex["input"].strip()
            else ex["instruction"]
        )
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to("cuda")

        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs, max_new_tokens=512,
                temperature=0.1, top_p=0.95, do_sample=True,
            )

        generated = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)
        if len(generated.strip()) > 50 and any(
            kw in generated for kw in ["class", "public", "import", "void", "return"]
        ):
            correct += 1

        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{total_eval} — {100*correct/(i+1):.1f}% pass rate")

    print(f"  Final: {100*correct/total_eval:.1f}% ({correct}/{total_eval})")
else:
    print("  test_dataset.jsonl not found — skipping evaluation.")

# ── Step 4: Merge adapters into bf16 ───────────────────────────────────
print(f"\n=== STEP 4: Merging adapters → bf16 ({MERGED_PATH}) ===")

model.save_pretrained_merged(MERGED_PATH, tokenizer, save_method="merged_16bit")
print(f"  Merged model saved.")

# ── Step 5: Quantize to GGUF Q4_K_M ───────────────────────────────────
print(f"\n=== STEP 5: Quantizing to GGUF Q4_K_M ===")
print(f"  3B Q4_K_M ≈ 1.9 GB — fast inference with Ollama")

model.save_pretrained_gguf(GGUF_PATH, tokenizer, quantization_method="q4_k_m")
print(f"  GGUF saved to {GGUF_PATH}")

# ── Step 6: Generate Ollama Modelfile ──────────────────────────────────
print("\n=== STEP 6: Writing Ollama Modelfile ===")

gguf_filename = Path(GGUF_PATH).name + ".gguf"

modelfile = f"""\
FROM ./{gguf_filename}

TEMPLATE \"\"\"<|im_start|>system
{{{{ .System }}}}<|im_end|>
<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
<|im_start|>assistant
{{{{ .Response }}}}<|im_end|>\"\"\"

SYSTEM \"\"\"You are an expert Java and Spring Boot programmer. Write clean, well-structured, production-quality code. Follow best practices including proper error handling, dependency injection, and RESTful API design patterns. When tools are available, use them to read files, edit code, and run commands.\"\"\"

PARAMETER temperature 0.1
PARAMETER top_p 0.95
PARAMETER repeat_penalty 1.05
PARAMETER num_predict 1024
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
"""

with open(MODELFILE, "w") as f:
    f.write(modelfile)
print(f"  Modelfile written to {MODELFILE}")

# ── Final summary ──────────────────────────────────────────────────────
print(f"\n{'='*70}")
print(f"  EXPORT COMPLETE")
print(f"{'='*70}")
print(f"""
  Files in {BASE_DIR}:
    merged_bf16/                 Full precision merged model
    {Path(GGUF_PATH).name}.gguf  GGUF quantized (~1.9 GB)
    Modelfile                    Ollama config

  To load into Ollama:
    ollama create springboot-coder -f Modelfile
    ollama run springboot-coder

  To run the agent:
    python agent.py [path/to/your/project]
""")
