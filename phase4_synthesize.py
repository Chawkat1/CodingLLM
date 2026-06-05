# Run: python phase4_synthesize.py
# Depends on: phase3_dedup.py (data/chunks_deduped.jsonl must exist)
# Requires: pip install anthropic | env: ANTHROPIC_API_KEY
# Optional env: TEACHER_MODEL (default: claude-sonnet-4-6)

import json
import os
import time
from pathlib import Path

import anthropic

BASE_DIR    = Path(__file__).parent
DATA_DIR    = BASE_DIR / "data"
PROMPTS_DIR = BASE_DIR / "prompts"
CHUNKS_IN   = DATA_DIR / "chunks_deduped.jsonl"
PAIRS_OUT   = DATA_DIR / "instruction_pairs.jsonl"
CHECKPOINT  = DATA_DIR / ".phase4_checkpoint.txt"

TEACHER_MODEL    = os.environ.get("TEACHER_MODEL", "claude-sonnet-4-6")
MAX_TOKENS       = 256
RATE_LIMIT_SLEEP = 0.4   # seconds between calls; adjust down if using Tier 3+

client = anthropic.Anthropic()


def load_prompt_template() -> str:
    path = PROMPTS_DIR / "instruction_synthesis.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"Prompt template not found: {path}\n"
            "Ensure prompts/instruction_synthesis.txt was created."
        )
    return path.read_text(encoding="utf-8")


def synthesize_instruction(
    chunk: dict,
    prompt_template: str,
    system_block: list[dict],
) -> str | None:
    context = (
        f"Chunk type : {chunk['chunk_type']}\n"
        f"Class      : {chunk.get('class_name') or '—'}\n"
        f"Method     : {chunk.get('method_name') or '—'}\n"
        f"Annotations: {', '.join(chunk.get('annotations', [])) or 'none'}"
    )
    user_content = (
        prompt_template
        .replace("{context}", context)
        .replace("{code}", chunk["raw_code"])
    )

    try:
        resp = client.messages.create(
            model=TEACHER_MODEL,
            max_tokens=MAX_TOKENS,
            system=system_block,
            messages=[{"role": "user", "content": user_content}],
        )
        return resp.content[0].text.strip()
    except anthropic.RateLimitError:
        print("  Rate limited — sleeping 60s")
        time.sleep(60)
        return synthesize_instruction(chunk, prompt_template, system_block)
    except anthropic.APIError as exc:
        print(f"  API error: {exc}")
        return None


def main() -> None:
    print("=" * 70)
    print(f"  PHASE 4 — Instruction Synthesis (model: {TEACHER_MODEL})")
    print("=" * 70)

    if not CHUNKS_IN.exists():
        raise FileNotFoundError(f"{CHUNKS_IN} not found. Run phase3_dedup.py first.")

    prompt_template = load_prompt_template()

    # System message with prompt caching — same for every request
    system_block = [
        {
            "type": "text",
            "text": (
                "You are a technical dataset builder creating training data for a "
                "Spring Boot code generation model. Write precise, actionable "
                "developer instructions in imperative style. "
                "Output only the instruction text — no preamble, no explanation."
            ),
            "cache_control": {"type": "ephemeral"},
        }
    ]

    chunks = [
        json.loads(line)
        for line in CHUNKS_IN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"  Chunks to process: {len(chunks):,}")

    # Resume support
    done_ids: set[str] = set()
    if CHECKPOINT.exists():
        done_ids = set(CHECKPOINT.read_text(encoding="utf-8").splitlines())
        print(f"  Resuming: {len(done_ids):,} already done")

    generated = 0
    errors    = 0

    with open(PAIRS_OUT, "a", encoding="utf-8") as fout, \
         open(CHECKPOINT, "a", encoding="utf-8") as ckpt:

        for i, chunk in enumerate(chunks):
            cid = chunk["chunk_id"]
            if cid in done_ids:
                continue

            if i % 200 == 0 and i > 0:
                print(f"  [{i}/{len(chunks)}]  generated={generated}  errors={errors}")

            instruction = synthesize_instruction(chunk, prompt_template, system_block)

            ckpt.write(cid + "\n")
            ckpt.flush()

            if not instruction or len(instruction) < 10:
                errors += 1
                continue

            pair = {
                "chunk_id":    cid,
                "instruction": instruction,
                "input":       "",
                "output":      chunk["code"],
                "metadata": {
                    "source_repo": chunk["source_repo"],
                    "chunk_type":  chunk["chunk_type"],
                    "class_name":  chunk.get("class_name"),
                    "method_name": chunk.get("method_name"),
                    "annotations": chunk.get("annotations", []),
                    "line_count":  chunk["line_count"],
                },
            }
            fout.write(json.dumps(pair) + "\n")
            fout.flush()
            generated += 1
            time.sleep(RATE_LIMIT_SLEEP)

    print(f"\n{'='*70}")
    print(f"  Generated:   {generated:,} instruction pairs")
    print(f"  Skipped:     {errors:,} (API errors / empty responses)")
    print(f"  Saved to:    {PAIRS_OUT}")
    print("  Next step:   python phase5_verify.py")


if __name__ == "__main__":
    main()
