"""
Phase 9.2-9.3 — RAG Retriever
===============================
Hybrid retrieval with reciprocal rank fusion and conditional context injection.

Design decisions from review:
  - No cross-encoder reranker (saves 280MB VRAM, adds noise at our latency)
  - Conditional RAG: first turn only, or when prompt references domain entities
  - Top-2 chunks (not 3) to save ~256 tokens of context budget
  - Each chunk hard-capped at 256 tokens
"""
from rag_indexer import CodebaseIndex

# ── Retrieval ──────────────────────────────────────────────────────────

MAX_CHUNKS = 2
MAX_CHUNK_TOKENS = 256
RRF_K = 60  # Reciprocal rank fusion constant


def reciprocal_rank_fusion(
    dense_results: list[tuple[int, float]],
    sparse_results: list[tuple[int, float]],
    k: int = RRF_K,
) -> list[tuple[int, float]]:
    """
    Combine dense (FAISS) and sparse (BM25) results using RRF.

    RRF score = 1 / (k + rank_dense) + 1 / (k + rank_sparse)

    This is more robust than raw score combination because FAISS
    and BM25 scores are on different scales.
    """
    scores: dict[int, float] = {}

    for rank, (idx, _) in enumerate(dense_results):
        scores[idx] = scores.get(idx, 0) + 1.0 / (k + rank + 1)

    for rank, (idx, _) in enumerate(sparse_results):
        scores[idx] = scores.get(idx, 0) + 1.0 / (k + rank + 1)

    # Sort by combined RRF score, descending
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked


def truncate_chunk(content: str, max_tokens: int = MAX_CHUNK_TOKENS) -> str:
    """Hard-truncate a chunk to max_tokens words."""
    words = content.split()
    if len(words) <= max_tokens:
        return content
    return ' '.join(words[:max_tokens]) + '\n... [truncated]'


def should_inject_rag(prompt: str, turn_number: int, index: 'CodebaseIndex' = None) -> bool:
    """
    Conditional RAG injection (plan §9.3).

    Concrete implementation:
      - Always inject on first turn
      - For subsequent turns, check if prompt contains any indexed
        identifier (class name, function name, file basename)
      - Skip if prompt is detailed with inline code (>200 tokens)
    """
    if turn_number == 0:
        return True

    words = prompt.split()

    # If prompt is detailed with code, skip RAG
    if len(words) > 200 and any(kw in prompt for kw in ['class ', 'def ', 'function ', 'public ']):
        return False

    # Check if prompt references any indexed identifier
    if index and hasattr(index, 'chunks') and index.chunks:
        # Build set of known identifiers from indexed chunks
        identifiers = set()
        for chunk in index.chunks:
            # File basenames (e.g., "UserController.java")
            basename = chunk['filepath'].split('/')[-1].split('\\')[-1]
            identifiers.add(basename.lower())
            name_no_ext = basename.rsplit('.', 1)[0].lower()
            identifiers.add(name_no_ext)

        # Substring match: does the prompt mention any known identifier?
        prompt_lower = prompt.lower()
        if any(ident in prompt_lower for ident in identifiers if len(ident) > 3):
            return True

    # Short prompts (likely vague) → inject RAG
    if len(words) < 30:
        return True

    return False


def retrieve(
    index: CodebaseIndex,
    query: str,
    top_k: int = MAX_CHUNKS,
) -> list[dict]:
    """
    Hybrid retrieval: FAISS dense + BM25 sparse, combined via RRF.
    Returns top-k chunks with metadata.
    """
    # Get candidates from both indices
    dense_results = index.search_dense(query, top_k=10)
    sparse_results = index.search_sparse(query, top_k=10)

    # Fuse rankings
    fused = reciprocal_rank_fusion(dense_results, sparse_results)

    # Return top-k with chunk data
    results = []
    for idx, score in fused[:top_k]:
        chunk = index.chunks[idx].copy()
        chunk['content'] = truncate_chunk(chunk['content'])
        chunk['rrf_score'] = score
        results.append(chunk)

    return results


def format_context(chunks: list[dict]) -> str:
    """
    Format retrieved chunks into a context string for injection
    into the system prompt.
    """
    if not chunks:
        return ""

    lines = ["[Relevant codebase context]:"]
    for i, chunk in enumerate(chunks, 1):
        filepath = chunk['filepath']
        start = chunk['start_line']
        end = chunk['end_line']
        content = chunk['content']
        lines.append(f"\n--- {filepath}:{start}-{end} ---")
        lines.append(content)

    return '\n'.join(lines)


# ── Public API ─────────────────────────────────────────────────────────

def get_rag_context(
    index: CodebaseIndex,
    prompt: str,
    turn_number: int = 0,
) -> str:
    """
    Main entry point for the agent.

    Returns context string to inject into system prompt,
    or empty string if RAG should be skipped this turn.
    """
    if not should_inject_rag(prompt, turn_number, index):
        return ""

    chunks = retrieve(index, prompt)
    return format_context(chunks)


# ── CLI Test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test RAG retrieval")
    parser.add_argument("project_root", help="Path to indexed project")
    parser.add_argument("query", help="Test query")
    args = parser.parse_args()

    index = CodebaseIndex(args.project_root)
    index.build()

    context = get_rag_context(index, args.query, turn_number=0)
    if context:
        print(context)
    else:
        print("RAG skipped for this query.")
