Here is the consolidated pipeline. Cloud-trained on a rented GPU, locally inferred on your 1660 Ti, with every technique I'm including justified or cut.

---

# Final Pipeline: QDoRA Fine-Tuning + RAG for Code Generation on a 6GB GPU

## Hardware & Deployment Model

**Training:** RunPod or Vast.ai RTX 3090 (24GB, Ampere, bf16, ~$0.25/hr). Total expected cost: $2–10 for the full project including iteration.

**Inference:** GTX 1660 Ti (6GB) running merged GGUF Q4_K_M model via Ollama.

**Development:** Local — write code, prepare data, debug on tiny subsets.

This split is non-negotiable. Do not train on the 1660 Ti unless you enjoy waiting 48 hours for what costs $1 in the cloud.

---

## Phase 1 — Environment

```
torch (CUDA 12.x)
transformers
peft
trl
bitsandbytes
accelerate
unsloth                      # mandatory for VRAM efficiency
datasets
evalplus                     # for HumanEval+/MBPP+ evaluation
sentence-transformers        # for RAG embedding
faiss-cpu or faiss-gpu       # for vector index
rank-bm25                    # for hybrid retrieval
datasketch                   # for MinHash+LSH dedup
tree-sitter + tree-sitter-python (and your target languages)
```

Compute dtype: `bf16` on the rented 3090; `fp16` if you ever need to run anything locally on the 1660 Ti.

---

## Phase 2 — Base Model

**Model:** `Qwen/Qwen2.5-Coder-3B-Instruct` (rent the 3090, you can afford the 3B during training).

If you OOM repeatedly, fall back to `Qwen2.5-Coder-1.5B-Instruct`. The 1.5B is still SOTA at its size class — not a downgrade, just a smaller ceiling.

**Loading config:**
```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
```

Freeze all base parameters. Enable `gradient_checkpointing` with `use_reentrant=False` (or via Unsloth: `use_gradient_checkpointing="unsloth"`).

---

## Phase 3 — Data

### 3.1 Sources
- `bigcode/the-stack-v2-dedup` (license-filtered for your target languages)
- `nvidia/OpenCodeInstruct`
- `HuggingFaceTB/self-oss-instruct`
- Your own domain pairs (manually curated or scraped from your codebase)

### 3.2 Repository-Level Near-Deduplication
If you're pulling raw code from `the-stack-v2` or scraping repos: apply **MinHash + LSH** at the repository level (not file level). Strips boilerplate forks while preserving project structure. Use `datasketch` with Jaccard threshold ~0.85, ~128 permutations.

Skip this step if you're only using already-deduplicated public instruction datasets.

### 3.3 Decontamination (non-negotiable)
Strict **10-gram substring overlap removal** against:
- HumanEval / HumanEval+
- MBPP / MBPP+
- BigCodeBench
- LiveCodeBench (if planning to evaluate on it)

If any 10-gram from a benchmark prompt or canonical solution appears in your training data, drop the example. Without this, your final pass@1 numbers are fiction.

### 3.4 Data Selection (Optional, Try It)
If your raw pool is large (>50k examples), apply **IFD scoring** (Li et al., 2024):

```
IFD(instruction, response) = perplexity(response | instruction) / perplexity(response)
```

Score every example using your base model (before training). Higher IFD = harder for the model to follow that instruction = more informative training signal. Take the top 40-60% by IFD score across K-means clusters of instruction embeddings (k=8-10) to preserve topic diversity.

This is an *if-time-permits* optimization. The decontamination above matters far more.

### 3.5 Data Augmentation (Optional)
If you have access to a stronger teacher model (Claude/GPT-4/Qwen2.5-Coder-32B via API), apply **Code Evol-Instruct** on your highest-IFD seeds. Mutate prompts along axes: add real-world constraints, deepen reasoning depth, require optimized complexity, change language. Execute the synthetic solutions where possible to verify they at least compile.

### 3.6 Quality Filtering
For synthetic data with unit tests available: use a **relaxed threshold** (~70% test pass rate, not 100%). Strict 100% filtering biases toward simple problems. For data without tests: skip filtering — letting bad examples through is less harmful than over-filtering.

### 3.7 Format
- Apply `tokenizer.apply_chat_template` exactly.
- Use `train_on_responses_only=True` (Unsloth) or `DataCollatorForCompletionOnlyLM` (TRL) — **mask loss on prompt tokens**. This is the single most common silent failure of code SFT.

### 3.8 Sequence Packing
TRL's BFD (Best-Fit Decreasing) packing:
```python
SFTConfig(packing=True, packing_strategy="bfd", ...)
```
Sequences sorted by length, packed into bins greedily. EOS tokens separate boundaries so attention doesn't bleed across examples. Expect 90%+ packing efficiency vs ~25% with naive padding.

### 3.9 Sequence Length
Start at **1024** on the 3090. Drop to 512 if VRAM is tight (it shouldn't be on a 3090 for a 3B model in NF4).

---

## Phase 4 — Adapter Configuration

```python
LoraConfig(
    r=16,                        # 32 if VRAM allows, after measuring
    lora_alpha=32,
    target_modules=[             # ALL linear layers, not just attention
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    use_dora=True,               # QDoRA — measurable improvement, no inference cost
    use_rslora=True,             # α/√r scaling, helps with rank stability
)
```

**LoRA+ asymmetric learning rates:** A matrix at `2e-4`, B matrix at `~3.2e-3` (16× ratio). Configure via `LoraPlusConfig` from the `lora-plus` package or by manually splitting parameter groups in your optimizer.

Justification stack:
- DoRA: consistent ~1-4 point improvements over LoRA across benchmarks, zero inference overhead since components merge.
- RS-LoRA: prevents rank collapse, lets you raise r without losing stability.
- LoRA+: free convergence speedup from a known gradient-flow asymmetry.
- All-linear targets: attention-only LoRA underperforms on code tasks by 3-5 points pass@1.

---

## Phase 5 — Training Configuration

```python
SFTConfig(
    per_device_train_batch_size=2,           # at 3B/seq1024 on 3090
    gradient_accumulation_steps=8,           # effective batch 16
    num_train_epochs=2,                      # code SFT overfits fast
    learning_rate=2e-4,                      # for A matrix; B will be 16×
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    optim="paged_adamw_8bit",
    bf16=True,                               # on the 3090
    gradient_checkpointing=True,
    packing=True,
    packing_strategy="bfd",
    max_seq_length=1024,
    logging_steps=10,
    eval_steps=200,
    save_steps=200,
    save_total_limit=3,
)
```

**Critical:** evaluate **pass@1 on a held-out HumanEval+ slice every 200 steps**, not just loss. Training loss can drop while pass@1 collapses (overfitting to surface form). Stop when held-out pass@1 plateaus or regresses, ignoring further loss reduction.

---

## Phase 6 — Evaluation

Run `evalplus` end-to-end:

```bash
evalplus.evaluate \
    --model your-merged-model \
    --dataset humaneval \
    --backend vllm \
    --greedy
```

Also run on `mbpp`. For pass@10, sample n=20 at temperature 0.8.

**Hard requirement:** compare against the *base* `Qwen2.5-Coder-3B-Instruct` under identical decoding parameters. If your fine-tuned pass@1 is below base, the run failed regardless of training loss. Iterate.

Optional additional benchmarks:
- **BigCodeBench** — tests library/API use, more realistic than HumanEval
- **LiveCodeBench** — contamination-resistant, updated regularly

---

## Phase 7 — Merge & Quantize for Deployment

```python
# In bf16 environment (on the cloud GPU)
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-3B-Instruct", torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, "your-checkpoint")
merged = model.merge_and_unload()
merged.save_pretrained("./merged-bf16")
```

**Do not** merge into the NF4-quantized base. Always dequantize to bf16 first, merge, then re-quantize for deployment. Merging into NF4 directly degrades quality measurably.

Then convert to GGUF for your local 1660 Ti:
```bash
python llama.cpp/convert_hf_to_gguf.py ./merged-bf16 --outfile model.gguf
./llama.cpp/llama-quantize model.gguf model-q4km.gguf Q4_K_M
```

Q4_K_M for a 3B model is ~1.9 GB. Fits comfortably on your 6GB card with ~4 GB headroom for KV cache and the RAG embedding model.

Download `model-q4km.gguf` to your local machine.

---

## Phase 8 — Local Inference via Ollama

```bash
# Create Modelfile referencing your GGUF
ollama create my-coder -f Modelfile
ollama run my-coder
```

Expose OpenAI-compatible API at `http://localhost:11434/v1`. Any client (Continue.dev, Cursor with custom endpoint, your own scripts) can hit this.

---

## Phase 9 — RAG Layer (The "Contextual NLP" Part)

This is what makes a 3B model punch above its weight on *your* codebase.

### 9.1 Indexing
- **Chunking:** AST-aware via `tree-sitter`. Chunk by function/class boundaries, not arbitrary character counts. Fallback chunk size 512 tokens for files without parseable structure.
- **Embedder:** `jinaai/jina-embeddings-v2-base-code` (code-specialized, 768-dim). Runs comfortably on your 1660 Ti alongside the GGUF model.
- **Vector store:** FAISS with IVF or HNSW index.
- **BM25 index:** built in parallel for hybrid retrieval.

### 9.2 Retrieval
Hybrid: dense (FAISS) + sparse (BM25), scores combined via reciprocal rank fusion. Top-20 candidates → cross-encoder reranker (`BAAI/bge-reranker-v2-m3`) → top-3 final chunks.

### 9.3 Prompt Injection (Conditional)
Do not blindly stuff context into every prompt. Apply a simple heuristic:
- If the user's prompt is detailed (>200 tokens, contains type signatures or constraints) → skip RAG, use the prompt as-is.
- If the user's prompt is short or references domain entities by name → run RAG, inject top 2-3 chunks.

This avoids wasting your model's small context window when retrieved context adds nothing.

### 9.4 Inference Parameters
- Temperature: 0.1–0.2 for code generation (precise, deterministic).
- Top-p: 0.95.
- Repetition penalty: 1.05.
- Max new tokens: 512–1024 depending on task.

---

## Execution Order

1. **Local:** Set up your environment, prepare a small test dataset (200 examples), get the pipeline running end-to-end on the 1660 Ti without crashing. This shakes out config bugs.
2. **Local:** Build your full curated dataset with decontamination + dedup.
3. **Cloud:** Rent a 3090, copy your code + data, run full training (~1-3 hours).
4. **Cloud:** Run `evalplus` against base and fine-tuned. Compare. Iterate if needed.
5. **Cloud:** Merge in bf16, quantize to Q4_K_M GGUF.
6. **Local:** Download GGUF, build Ollama Modelfile, set up RAG indexing on your target codebase.
7. **Local:** Use the system. Collect failure cases. Feed back into the next training iteration.

---

## What Will Actually Determine Success

Not the technique list. The training pipeline is now well-specified — what determines outcome from here:

1. **Quality of your instruction-response pairs.** A few thousand carefully-written, decontaminated, domain-focused examples beat 100k scraped ones.
2. **Honest evaluation.** If you cheat on contamination, you'll think the model works when it doesn't.
3. **Iteration cycles.** Plan for 3-5 training runs, not one. The first run will surface problems you didn't anticipate.

Stop reading research papers now. The pipeline is sufficient. Execute it.