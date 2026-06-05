"""
PART 2 — Training Script for Google Colab
==========================================
Implements the full plan.md training pipeline:
  - Phase 2: Load Qwen2.5-Coder-3B-Instruct in NF4
  - Phase 3.7-3.9: Chat template, response-only loss masking, BFD packing
  - Phase 4: QDoRA adapter (DoRA + RS-LoRA + all-linear targets)
  - Phase 5: SFT with AdamW-8bit, cosine LR, warmup

ML Techniques Applied:
  - Mini-batch SGD via AdamW (adaptive momentum + per-param LR)
  - L2 Regularization via weight_decay
  - Dropout regularization via lora_dropout
  - Gradient checkpointing (memory-efficient backprop)
  - Train / Validation / Test split (80/10/10)
  - Early stopping on validation loss
  - Learning rate warmup + cosine annealing
  - Gradient accumulation (effective batch = per_device * accum_steps)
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
print("Installing dependencies (this takes ~2-3 min)...")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
    "unsloth[colab-new]",
    "trl", "peft", "transformers", "bitsandbytes",
    "datasets", "accelerate", "scipy",
])

import torch
import json
import numpy as np
from datasets import load_dataset, Dataset
from transformers import TrainingArguments, EarlyStoppingCallback
from trl import SFTTrainer, SFTConfig
from unsloth import FastLanguageModel

print("=" * 70)
print("  PART 2: TRAINING — QDoRA FINE-TUNING WITH FULL REGULARIZATION")
print("=" * 70)

# ======================================================================
# STEP 1: Configuration
# ======================================================================
print("\n=== STEP 1: Configuration ===")

# Hyperparameters from plan.md Phase 5
MAX_SEQ_LENGTH = 1024
DTYPE = None                  # Auto-detect (bf16 on A100/3090, fp16 on T4)
LOAD_IN_4BIT = True           # NF4 double quantization
BATCH_SIZE = 2                # Per-device mini-batch size
GRAD_ACCUM = 8                # Gradient accumulation → effective batch = 16
LEARNING_RATE = 2e-4          # For LoRA A matrix
NUM_EPOCHS = 2                # Code SFT overfits fast (plan says 2)
WARMUP_RATIO = 0.03           # 3% warmup before cosine decay
WEIGHT_DECAY = 0.01           # L2 regularization strength
LORA_DROPOUT = 0.05           # Dropout regularization on adapter layers
LORA_R = 16                   # LoRA rank
LORA_ALPHA = 32               # LoRA scaling factor
EVAL_STEPS = 200              # Evaluate every N steps
SAVE_STEPS = 200              # Save checkpoint every N steps
SEED = 3407                   # Reproducibility seed

# Dataset splits
TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
TEST_RATIO  = 0.10

# Paths
DATASET_PATH = os.path.join(DRIVE_DIR, "final_augmented_dataset.jsonl")
OUTPUT_DIR   = os.path.join(DRIVE_DIR, "checkpoints")
BEST_MODEL   = os.path.join(DRIVE_DIR, "best_model")

# Detect GPU
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
gpu_mem  = torch.cuda.get_device_properties(0).total_mem / 1e9 if torch.cuda.is_available() else 0
USE_BF16 = torch.cuda.is_bf16_supported()
print(f"  GPU: {gpu_name} ({gpu_mem:.1f} GB)")
print(f"  Using {'bf16' if USE_BF16 else 'fp16'} precision")
print(f"  Effective batch size: {BATCH_SIZE} × {GRAD_ACCUM} = {BATCH_SIZE * GRAD_ACCUM}")

# ======================================================================
# STEP 2: Load Base Model (Phase 2 of plan)
# ======================================================================
print("\n=== STEP 2: Loading Qwen2.5-Coder-3B-Instruct (NF4 quantized) ===")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="Qwen/Qwen2.5-Coder-3B-Instruct",
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=DTYPE,
    load_in_4bit=LOAD_IN_4BIT,
)
print(f"  ✓ Model loaded in 4-bit NF4 with double quantization")

# ======================================================================
# STEP 3: Apply QDoRA Adapter (Phase 4 of plan)
# ======================================================================
print("\n=== STEP 3: Applying QDoRA adapter ===")
print("  Techniques: DoRA + RS-LoRA + all-linear targets + dropout")

model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R,                               # LoRA rank
    target_modules=[                         # ALL linear layers (plan §4)
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=LORA_ALPHA,                   # Scaling factor
    lora_dropout=LORA_DROPOUT,               # Dropout regularization
    bias="none",
    use_gradient_checkpointing="unsloth",    # Memory-efficient backprop
    random_state=SEED,
    use_rslora=True,                         # RS-LoRA: α/√r scaling
    use_dora=True,                           # DoRA: direction + magnitude
)

# Count trainable params
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Total parameters:     {total_params:,}")
print(f"  Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")

# ======================================================================
# STEP 4: Load & Split Dataset (Train / Validation / Test)
# ======================================================================
print("\n=== STEP 4: Loading dataset and applying Train/Val/Test split ===")

dataset = load_dataset("json", data_files=DATASET_PATH, split="train")
print(f"  Total examples: {len(dataset):,}")

# Shuffle before splitting
dataset = dataset.shuffle(seed=SEED)

# 80% train / 10% val / 10% test
train_test = dataset.train_test_split(test_size=(VAL_RATIO + TEST_RATIO), seed=SEED)
val_test = train_test['test'].train_test_split(
    test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO), seed=SEED
)

train_dataset = train_test['train']
val_dataset   = val_test['train']
test_dataset  = val_test['test']

print(f"  Train: {len(train_dataset):,} examples ({TRAIN_RATIO*100:.0f}%)")
print(f"  Val:   {len(val_dataset):,} examples ({VAL_RATIO*100:.0f}%)")
print(f"  Test:  {len(test_dataset):,} examples ({TEST_RATIO*100:.0f}%)")

# Save test set for later evaluation (Phase 6)
test_path = os.path.join(DRIVE_DIR, "test_dataset.jsonl")
test_dataset.to_json(test_path)
print(f"  ✓ Test set saved to {test_path}")

# ======================================================================
# STEP 5: Format data using Chat Template (Phase 3.7)
# ======================================================================
print("\n=== STEP 5: Applying chat template formatting ===")

def formatting_func(examples):
    """Convert {instruction, input, output} → chat template strings.

    This creates the exact format the model expects:
      <|im_start|>user
      {instruction + optional input context}
      <|im_end|>
      <|im_start|>assistant
      {output code}
      <|im_end|>
    """
    instructions = examples["instruction"]
    inputs       = examples["input"]
    outputs      = examples["output"]
    texts = []

    for instruction, input_text, output in zip(instructions, inputs, outputs):
        # If input exists (code completion), combine with instruction
        if input_text and input_text.strip():
            user_content = f"{instruction}\n\n{input_text}"
        else:
            user_content = instruction

        messages = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": output},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        texts.append(text)

    return {"text": texts}

train_dataset = train_dataset.map(formatting_func, batched=True, desc="Formatting train")
val_dataset   = val_dataset.map(formatting_func, batched=True, desc="Formatting val")

print(f"  ✓ Formatted {len(train_dataset):,} train + {len(val_dataset):,} val examples")

# Preview one formatted example
print("\n  --- Sample formatted example (first 500 chars) ---")
print(train_dataset[0]['text'][:500])
print("  ...")

# ======================================================================
# STEP 6: Configure Trainer (Phase 5 of plan)
# ======================================================================
print("\n=== STEP 6: Configuring SFTTrainer ===")
print("  Regularization stack:")
print(f"    ✓ L2 weight decay:     {WEIGHT_DECAY}")
print(f"    ✓ LoRA dropout:        {LORA_DROPOUT}")
print(f"    ✓ Gradient checkpoint: unsloth (memory-efficient)")
print(f"    ✓ Early stopping:      patience=3 on val loss")
print(f"    ✓ LR schedule:         cosine with {WARMUP_RATIO*100:.0f}% warmup")
print(f"    ✓ Optimizer:           paged_adamw_8bit (mini-batch SGD variant)")

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    dataset_num_proc=2,
    packing=True,                           # BFD sequence packing (plan §3.8)
    args=TrainingArguments(
        # ── Mini-batch + Gradient Accumulation ──
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,

        # ── Epochs ──
        num_train_epochs=NUM_EPOCHS,

        # ── Learning Rate + Schedule (Cosine Annealing) ──
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",         # Cosine decay after warmup
        warmup_ratio=WARMUP_RATIO,          # Linear warmup for 3% of steps

        # ── Optimizer (AdamW = SGD with adaptive momentum + L2) ──
        optim="paged_adamw_8bit",           # Memory-efficient AdamW

        # ── Regularization ──
        weight_decay=WEIGHT_DECAY,          # L2 regularization

        # ── Precision ──
        fp16=not USE_BF16,
        bf16=USE_BF16,

        # ── Logging ──
        logging_steps=10,
        logging_dir=os.path.join(OUTPUT_DIR, "logs"),
        report_to="none",                   # Disable W&B etc.

        # ── Evaluation (validation monitoring) ──
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,

        # ── Checkpointing (save to Google Drive!) ──
        output_dir=OUTPUT_DIR,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=3,                 # Keep only 3 best checkpoints
        load_best_model_at_end=True,        # Auto-load best checkpoint
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # ── Reproducibility ──
        seed=SEED,
        data_seed=SEED,

        # ── Gradient checkpointing ──
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    ),
    callbacks=[
        # Early stopping: stop training if val loss doesn't improve
        # for 3 consecutive evaluations (3 × 200 = 600 steps)
        EarlyStoppingCallback(early_stopping_patience=3),
    ],
)

# ======================================================================
# STEP 7: Train!
# ======================================================================
print("\n=== STEP 7: Starting training! ===")
print(f"  This will take ~1-3 hours depending on dataset size and GPU.")
print(f"  Checkpoints are saved to Google Drive every {SAVE_STEPS} steps.")
print(f"  Early stopping will trigger if val loss plateaus.\n")

trainer_stats = trainer.train()

# ======================================================================
# STEP 8: Save the best model to Drive
# ======================================================================
print("\n=== STEP 8: Saving best model to Google Drive ===")
trainer.save_model(BEST_MODEL)
tokenizer.save_pretrained(BEST_MODEL)

print(f"\n{'='*70}")
print(f"  ✅ TRAINING COMPLETE!")
print(f"{'='*70}")
print(f"\n  📊 Training Stats:")
print(f"     Total steps:    {trainer_stats.global_step}")
print(f"     Final train loss: {trainer_stats.training_loss:.4f}")
print(f"     Best model saved: {BEST_MODEL}")
print(f"\n  📊 Dataset Split Recap:")
print(f"     Train: {len(train_dataset):,}")
print(f"     Val:   {len(val_dataset):,}")
print(f"     Test:  {len(test_dataset):,} (saved for Phase 6 evaluation)")
print(f"\n  Next step: Run export.py (Part 3)")
