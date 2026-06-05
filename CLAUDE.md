# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

---

## Spring Boot Dataset v2 — Active Pipeline

**Current phase:** Phase 0 complete — all scripts written. Ready to run Phase 1.

**Decision log:**
- Replaced Fuleee/VBS2004/OpenCodeInstruct/Glaive sources (rated C+/mediocre) with real GitHub repos + teacher-model instruction synthesis
- Teacher model: `claude-sonnet-4-6` (override with `TEACHER_MODEL` env var)
- Verification: `javac` with extracted Maven classpath (faster than `mvn compile` per file)
- "soft_verified" kept: code with only "cannot find symbol" errors (valid structure, missing project-specific types)
- Bottom 10% by quality score discarded; 70/20 train/eval split

**Files created:**
```
phase1_discover.py         # GitHub API → data/sources.jsonl
phase2_extract.py          # Clone + tree-sitter → data/chunks_raw.jsonl
phase3_dedup.py            # MinHash dedup → data/chunks_deduped.jsonl
phase4_synthesize.py       # Claude API instruction gen → data/instruction_pairs.jsonl
phase5_verify.py           # javac compilation → data/verified_pairs.jsonl
phase6_decontaminate.py    # 10-gram filter → data/decontaminated.jsonl
phase7_stratify.py         # Quality score → data/springboot_v2.jsonl + _eval.jsonl
phase8_report.py           # → data/REPORT.md
prompts/instruction_synthesis.txt
data/sandbox/pom.xml       # Spring Boot 3.2.5 compile sandbox
```

**Run order:**
```bash
# Prerequisites (run once):
git config --system core.longpaths true   # Windows only — avoids MAX_PATH errors
pip install requests gitpython tree-sitter tree-sitter-java datasketch anthropic datasets beautifulsoup4 lxml

# Pipeline:
python phase1_discover.py    # env: GITHUB_TOKEN
python phase2_extract.py
python phase3_dedup.py
python phase4_synthesize.py  # env: ANTHROPIC_API_KEY [, TEACHER_MODEL]
python phase5_verify.py      # requires: JDK 17+, Maven 3.x on PATH
python phase6_decontaminate.py
python phase7_stratify.py
python phase8_report.py
```

**Stop conditions (check before continuing):**
- Phase 1 < 300 repos → lower MIN_STARS in phase1_discover.py
- Phase 3 dedup ratio > 70% → check extraction logic
- Phase 5 pass rate < 40% after 200 samples → debug sandbox (pom.xml, JDK version)
- Phase 7 train set < 8,000 → pipeline needs more input; revisit earlier phases

**Target outputs:**
- `data/springboot_v2.jsonl` — 8,000–15,000 verified training examples
- `data/springboot_v2_eval.jsonl` — ~2,000 held-out evaluation examples
- `data/REPORT.md` — full pipeline statistics

---

## Workspace Overview

This is a two-part workspace:

1. **`claw-code-main/`** — A clean-room Rust rewrite of an AI agent harness (the active systems project). Has its own `CLAUDE.md` with full detail.
2. **Root-level Python scripts** — A standalone fine-tuning + inference pipeline for a locally-deployed code generation agent (Qwen2.5-Coder via Ollama).

These are independent projects that happen to share a directory. The datasets (`.jsonl` files, ~160 GB total) are training artifacts; do not commit or move them.

---

## Root-Level Python Scripts

### Commands

```bash
python agent.py                  # run the terminal agent (requires Ollama + springboot-coder model)
python train.py                  # QDoRA fine-tuning (requires GPU with 16GB+ VRAM)
python rag_indexer.py            # build/update FAISS + BM25 hybrid index
python rag_retriever.py          # query the RAG index
python export.py                 # export dataset to HuggingFace format
python smoke_test.py             # quick sanity check on the agent
python agent_eval.py             # run HumanEval+ evaluation harness
```

Environment variables:
```bash
OLLAMA_HOST=http://localhost:11434   # default; override to point at remote Ollama
AGENT_MODEL=springboot-coder         # Ollama model name served locally
```

### Architecture

**Training pipeline (`train.py`):**
- Base model: `Qwen/Qwen2.5-Coder-3B-Instruct` (falls back to 1.5B on OOM)
- QDoRA via Unsloth: r=16, alpha=32, all-linear targets, 4-bit NF4 quantization
- SEQ_LEN=2048, batch=4, grad accumulation=4 → effective batch 16
- Early stopping on HumanEval+ pass@1

**Data pipeline (`data.py`, `augment_with_opencode.py`):**
- Sources: `bigcode/the-stack-v2`, `nvidia/OpenCodeInstruct`, `HuggingFaceTB/self-oss-instruct`
- Dedup: MinHash + LSH at repo level (datasketch, Jaccard ~0.85, 128 permutations)
- Decontamination: 10-gram substring removal against HumanEval/MBPP benchmarks
- Output: `final_clean_dataset.jsonl` → `final_mixed_springboot_dataset.jsonl`

**RAG layer (`rag_indexer.py`, `rag_retriever.py`):**
- AST chunking via tree-sitter at function/class boundaries
- Jina code embeddings (768-dim, CPU-friendly) → FAISS flat index
- BM25 (rank-bm25) for lexical retrieval; results fused and reranked
- Incremental: tracks file mtimes to skip unchanged files

**Terminal agent (`agent.py`):**
- Connects to Ollama-served model at `OLLAMA_HOST`
- Hard limits: 15 turns, 3 tool calls/turn, 50 total tool calls
- Sliding history: only last 3 turns in context (older turns dropped)
- Context budget: 4096 tokens (tool defs ~400, RAG 0–512, history ~2000, generation ~500)
- BashTool with explicit block list (`rm -rf`, `git push`, `curl | sh`, etc.)
- Serial tool execution only (no parallel calls)

**`collab/` directory:** Separate scripts (`datacollab.py`, `export.py`, `train.py`) for dataset collaboration workflows — run independently from the root scripts.

---

## Claw Code Rewrite (`claw-code-main/`)

See `claw-code-main/CLAUDE.md` for full detail. Quick reference:

```bash
# From claw-code-main/rust/
cargo build --release
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check
```

Key crates: `runtime` (session/tools/MCP/permissions), `api` (provider abstraction), `claw-cli` (REPL binary), `plugins` (hook pipeline).

Lint rule: `unsafe_code = "forbid"` workspace-wide; clippy pedantic enforced.
