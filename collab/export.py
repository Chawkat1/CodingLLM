"""
PART 3 — Export & Quantize for Local Deployment
=================================================
Implements plan.md Phases 6-8:
  - Phase 6: Evaluate on test set
  - Phase 7: Merge QDoRA adapters into bf16 base, quantize to GGUF Q4_K_M
  - Phase 8: Prepare Ollama Modelfile for local 1660 Ti inference

The final GGUF file (~1.9 GB) fits on your GTX 1660 Ti with ~4 GB
headroom for KV cache and the RAG embedding model.
"""
import os
import subprocess
import sys

# ── Google Drive mount ─────────────────────────────────────────────────
from google.colab import drive
drive.mount('/content/drive')
DRIVE_DIR = '/content/drive/MyDrive/CodingLLM'
os.chdir(DRIVE_DIR)

# ── Install dependencies ──────────────────────────────────────────────
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
    "unsloth[colab-new]",
    "trl", "peft", "transformers", "bitsandbytes",
    "datasets", "accelerate",
])

import torch
import json
import numpy as np
from datasets import load_dataset
from unsloth import FastLanguageModel

print("=" * 70)
print("  PART 3: EXPORT — MERGE, QUANTIZE, AND PREPARE FOR LOCAL DEPLOYMENT")
print("=" * 70)

# ======================================================================
# STEP 1: Load the best trained model
# ======================================================================
print("\n=== STEP 1: Loading best trained model from Drive ===")

BEST_MODEL = os.path.join(DRIVE_DIR, "best_model")
MAX_SEQ_LENGTH = 1024

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BEST_MODEL,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
)
print(f"  ✓ Model loaded from {BEST_MODEL}")

# ======================================================================
# STEP 2: Quick smoke test — generate code before exporting
# ======================================================================
print("\n=== STEP 2: Smoke test — generating sample code ===")

FastLanguageModel.for_inference(model)

test_prompts = [
    "Write a Spring Boot REST controller for managing users with CRUD operations.",
    "Create a Java class that implements a binary search algorithm.",
    "Write a Spring Boot JPA entity for a Product with id, name, price, and category fields.",
]

for i, prompt in enumerate(test_prompts):
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt"
    ).to("cuda")

    outputs = model.generate(
        input_ids=inputs,
        max_new_tokens=512,
        temperature=0.1,        # Low temp for precise code (plan §9.4)
        top_p=0.95,
        repetition_penalty=1.05,
        do_sample=True,
    )

    generated = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)
    print(f"\n  --- Test {i+1}: {prompt[:60]}... ---")
    print(f"  {generated[:300]}...")
    print()

# ======================================================================
# STEP 3: Evaluate on held-out test set (Phase 6)
# ======================================================================
print("\n=== STEP 3: Evaluating on test set ===")

test_path = os.path.join(DRIVE_DIR, "test_dataset.jsonl")
if os.path.exists(test_path):
    test_dataset = load_dataset("json", data_files=test_path, split="train")
    print(f"  Test set: {len(test_dataset):,} examples")

    # Simple evaluation: check if generated code compiles / matches expectations
    # We'll compute a rough "completion rate" — does the model produce non-empty output?
    correct = 0
    total_eval = min(100, len(test_dataset))  # Evaluate on 100 samples max

    for i in range(total_eval):
        example = test_dataset[i]
        instruction = example['instruction']
        input_text = example.get('input', '')

        if input_text and input_text.strip():
            user_content = f"{instruction}\n\n{input_text}"
        else:
            user_content = instruction

        messages = [{"role": "user", "content": user_content}]
        inputs = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_tensors="pt"
        ).to("cuda")

        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs,
                max_new_tokens=512,
                temperature=0.1,
                top_p=0.95,
                do_sample=True,
            )

        generated = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)

        # Basic quality check: non-empty, contains Java keywords
        if (len(generated.strip()) > 50 and
            any(kw in generated for kw in ['class', 'public', 'import', 'void', 'return'])):
            correct += 1

        if (i + 1) % 20 == 0:
            print(f"  Progress: {i+1}/{total_eval} — Current rate: {100*correct/(i+1):.1f}%")

    completion_rate = 100 * correct / total_eval
    print(f"\n  ✓ Completion rate on test set: {completion_rate:.1f}% ({correct}/{total_eval})")
    print(f"    (This is a rough metric. For proper eval, use evalplus in Phase 6.)")
else:
    print("  ⚠ test_dataset.jsonl not found. Skipping evaluation.")

# ======================================================================
# STEP 4: Merge adapters and save in bf16 (Phase 7)
# ======================================================================
print("\n=== STEP 4: Merging QDoRA adapters into base model (bf16) ===")
print("  IMPORTANT: Merging into bf16 first, NOT into NF4 (plan §7)")

merged_path = os.path.join(DRIVE_DIR, "merged_bf16")
model.save_pretrained_merged(
    merged_path,
    tokenizer,
    save_method="merged_16bit",
)
print(f"  ✓ Merged model saved to: {merged_path}")

# ======================================================================
# STEP 5: Quantize to GGUF Q4_K_M (Phase 7)
# ======================================================================
print("\n=== STEP 5: Quantizing to GGUF Q4_K_M ===")
print("  Q4_K_M for 3B model ≈ 1.9 GB — fits on your 1660 Ti with 4 GB headroom")

gguf_path = os.path.join(DRIVE_DIR, "springboot-coder-q4km")
model.save_pretrained_gguf(
    gguf_path,
    tokenizer,
    quantization_method="q4_k_m",
)
print(f"  ✓ GGUF model saved to: {gguf_path}")

# ======================================================================
# STEP 6: Generate Ollama Modelfile (Phase 8)
# ======================================================================
print("\n=== STEP 6: Generating Ollama Modelfile ===")

modelfile_content = """FROM ./springboot-coder-q4km.gguf

# Template matching Qwen2.5-Coder-Instruct chat format
TEMPLATE \"\"\"<|im_start|>system
{{ .System }}<|im_end|>
<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
{{ .Response }}<|im_end|>\"\"\"

# System prompt for code generation
SYSTEM \"\"\"You are an expert Java and Spring Boot programmer. Write clean, well-structured, production-quality code. Follow best practices including proper error handling, dependency injection, and RESTful API design patterns.\"\"\"

# Inference parameters (plan §9.4)
PARAMETER temperature 0.1
PARAMETER top_p 0.95
PARAMETER repeat_penalty 1.05
PARAMETER num_predict 1024
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
"""

modelfile_path = os.path.join(DRIVE_DIR, "Modelfile")
with open(modelfile_path, 'w') as f:
    f.write(modelfile_content)
print(f"  ✓ Modelfile saved to: {modelfile_path}")

# ======================================================================
# Final Summary
# ======================================================================
print(f"\n{'='*70}")
print(f"  ✅ EXPORT COMPLETE! Everything is saved to your Google Drive.")
print(f"{'='*70}")
print(f"""
  📦 Files in Google Drive > CodingLLM:
     1. merged_bf16/          — Full precision merged model
     2. springboot-coder-q4km — GGUF quantized model (~1.9 GB)
     3. Modelfile             — Ollama configuration file
     4. test_dataset.jsonl    — Held-out test set for future eval

  🖥️  To deploy on your local GTX 1660 Ti:
     1. Download the GGUF file + Modelfile to your PC
     2. Install Ollama: https://ollama.ai
     3. In your terminal, run:
        ollama create springboot-coder -f Modelfile
        ollama run springboot-coder

  🧪 To properly benchmark (Phase 6 of plan):
     evalplus.evaluate --model merged_bf16 --dataset humaneval --backend vllm --greedy

  🔄 To iterate (plan says 3-5 runs):
     1. Use the model, collect failure cases
     2. Add them to your dataset
     3. Re-run train.py with the augmented dataset
""")
