"""
Local Training Script — RTX 5080 16GB (Windows native)
=======================================================
QDoRA fine-tuning of Qwen2.5-Coder-3B-Instruct on the merged Spring Boot dataset.

SETUP (run once before this script):
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
  pip install "unsloth[windows-cuda]" trl peft transformers bitsandbytes datasets accelerate scipy

  RTX 5080 is Blackwell (SM_120) — requires CUDA 12.8+ and PyTorch 2.7+.
  If unsloth[windows-cuda] fails, try: pip install unsloth

MODEL NOTE:
  Unsloth needs the HuggingFace format, not Ollama's GGUF.
  Set LOCAL_MODEL_PATH to an existing HF-format directory if you have one,
  otherwise leave it as the HF repo ID and it will download (once) to HF cache.
"""
import os
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import TrainingArguments, EarlyStoppingCallback
from trl import SFTTrainer
from unsloth import FastLanguageModel

print("=" * 70)
print("  LOCAL TRAINING — QDoRA FINE-TUNING (RTX 5080 16GB)")
print("=" * 70)

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent
DATASET_PATH = str(BASE_DIR / "final_augmented_dataset.jsonl")
OUTPUT_DIR   = str(BASE_DIR / "checkpoints")
BEST_MODEL   = str(BASE_DIR / "best_model")
TEST_PATH    = str(BASE_DIR / "test_dataset.jsonl")

# Set to a local HF-format directory if you already have the model on disk,
# e.g. r"C:\Users\User\models\Qwen2.5-Coder-3B-Instruct"
# Otherwise leave as HF repo ID to download from HuggingFace.
LOCAL_MODEL_PATH = "Qwen/Qwen2.5-Coder-3B-Instruct"

# ── Hyperparameters (tuned for 16GB VRAM) ─────────────────────────────
MAX_SEQ_LENGTH = 2048          # Was 1024 on T4 — doubled with 16GB
LOAD_IN_4BIT   = True          # NF4 double quantization (~2GB for 3B)
BATCH_SIZE     = 4             # Was 2 — doubled, plenty of headroom
GRAD_ACCUM     = 4             # Effective batch = 16 (same as before)
LEARNING_RATE  = 2e-4
NUM_EPOCHS     = 2
WARMUP_RATIO   = 0.03
WEIGHT_DECAY   = 0.01
LORA_DROPOUT   = 0.05
LORA_R         = 16
LORA_ALPHA     = 32
EVAL_STEPS     = 200
SAVE_STEPS     = 200
SEED           = 3407

TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
TEST_RATIO  = 0.10

# ── GPU check ──────────────────────────────────────────────────────────
if not torch.cuda.is_available():
    raise RuntimeError("CUDA not available. Check your driver and PyTorch install.")

gpu_name = torch.cuda.get_device_name(0)
gpu_mem  = torch.cuda.get_device_properties(0).total_memory / 1e9
USE_BF16 = torch.cuda.is_bf16_supported()

print(f"\n  GPU:       {gpu_name} ({gpu_mem:.1f} GB)")
print(f"  Precision: {'bf16' if USE_BF16 else 'fp16'}")
print(f"  Seq len:   {MAX_SEQ_LENGTH}")
print(f"  Effective batch: {BATCH_SIZE} x {GRAD_ACCUM} = {BATCH_SIZE * GRAD_ACCUM}")

# ── Step 1: Load model ─────────────────────────────────────────────────
print(f"\n=== STEP 1: Loading {LOCAL_MODEL_PATH} (NF4) ===")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=LOCAL_MODEL_PATH,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,              # auto: bf16 on RTX 5080
    load_in_4bit=LOAD_IN_4BIT,
)
print("  Model loaded.")

# ── Step 2: Apply QDoRA adapter ────────────────────────────────────────
print("\n=== STEP 2: Applying QDoRA adapter (DoRA + RS-LoRA) ===")

model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=SEED,
    use_rslora=True,
    use_dora=True,
)

total      = sum(p.numel() for p in model.parameters())
trainable  = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

# ── Step 3: Load & split dataset ───────────────────────────────────────
print(f"\n=== STEP 3: Loading dataset from {DATASET_PATH} ===")

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"{DATASET_PATH} not found.\n"
        "Run augment_with_opencode.py first to build final_augmented_dataset.jsonl"
    )

dataset = load_dataset("json", data_files=DATASET_PATH, split="train")
print(f"  Total: {len(dataset):,}")

dataset    = dataset.shuffle(seed=SEED)
train_test = dataset.train_test_split(test_size=VAL_RATIO + TEST_RATIO, seed=SEED)
val_test   = train_test["test"].train_test_split(
    test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO), seed=SEED
)

train_dataset = train_test["train"]
val_dataset   = val_test["train"]
test_dataset  = val_test["test"]

print(f"  Train: {len(train_dataset):,}  Val: {len(val_dataset):,}  Test: {len(test_dataset):,}")
test_dataset.to_json(TEST_PATH)
print(f"  Test set saved to {TEST_PATH}")

# ── Step 4: Format with chat template ──────────────────────────────────
print("\n=== STEP 4: Applying Qwen chat template ===")

def formatting_func(examples):
    texts = []
    for instruction, input_text, output in zip(
        examples["instruction"], examples["input"], examples["output"]
    ):
        user_content = (
            f"{instruction}\n\n{input_text}" if input_text and input_text.strip()
            else instruction
        )
        messages = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": output},
        ]
        texts.append(tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        ))
    return {"text": texts}

train_dataset = train_dataset.map(formatting_func, batched=True, desc="Formatting train")
val_dataset   = val_dataset.map(formatting_func, batched=True, desc="Formatting val")
print(f"  Done. Sample (first 300 chars):")
print(f"  {train_dataset[0]['text'][:300]}")

# ── Step 5: Train ──────────────────────────────────────────────────────
print("\n=== STEP 5: Training ===")

os.makedirs(OUTPUT_DIR, exist_ok=True)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    dataset_num_proc=4,        # More CPU workers on Core Ultra 9 275HX
    packing=True,
    args=TrainingArguments(
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_ratio=WARMUP_RATIO,
        optim="paged_adamw_8bit",
        weight_decay=WEIGHT_DECAY,
        fp16=not USE_BF16,
        bf16=USE_BF16,
        logging_steps=10,
        logging_dir=os.path.join(OUTPUT_DIR, "logs"),
        report_to="none",
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        output_dir=OUTPUT_DIR,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=SEED,
        data_seed=SEED,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    ),
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
)

trainer_stats = trainer.train()

# ── Step 6: Save ───────────────────────────────────────────────────────
print("\n=== STEP 6: Saving best model ===")
trainer.save_model(BEST_MODEL)
tokenizer.save_pretrained(BEST_MODEL)

print(f"\n{'='*70}")
print(f"  TRAINING COMPLETE")
print(f"{'='*70}")
print(f"  Steps:       {trainer_stats.global_step}")
print(f"  Train loss:  {trainer_stats.training_loss:.4f}")
print(f"  Best model:  {BEST_MODEL}")
print(f"  Next step:   python export.py")
