"""
Phase 9.1 — RAG Indexer
========================
AST-aware codebase indexer for local code-assisted generation.
Runs on your GTX 1660 Ti alongside the GGUF model.

Features:
  - tree-sitter chunking (function/class boundaries for Java/Python)
  - Fallback sliding-window chunking for non-AST files (YAML, SQL, XML, etc.)
  - Jina code embeddings (runs on CPU to save VRAM)
  - FAISS IndexFlatIP (exact search, correct for <100k chunks)
  - BM25 sparse index for keyword matching
  - File-mtime tracking for incremental updates
"""
import os
import json
import time
import hashlib
import argparse
import numpy as np
from pathlib import Path
from typing import Optional

# Lazy imports — installed at first run
def _ensure_deps():
    import subprocess, sys
    deps = ["sentence-transformers", "faiss-cpu", "rank-bm25"]
    for dep in deps:
        try:
            __import__(dep.replace("-", "_").split("[")[0])
        except ImportError:
            print(f"  Installing {dep}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", dep, "-q"])

_ensure_deps()

import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# ── Configuration ──────────────────────────────────────────────────────

INDEX_DIR = Path.home() / ".codingllm" / "index"
MTIME_FILE = INDEX_DIR / "file_mtimes.json"
CHUNKS_FILE = INDEX_DIR / "chunks.json"
FAISS_FILE = INDEX_DIR / "faiss.index"
BM25_FILE = INDEX_DIR / "bm25_corpus.json"

EMBED_MODEL = "jinaai/jina-embeddings-v2-base-code"
EMBED_DIM = 768
MAX_CHUNK_TOKENS = 512       # Max tokens per chunk
OVERLAP_TOKENS = 64          # Overlap for sliding window fallback
BATCH_SIZE = 32              # Embedding batch size

# File extensions to index
CODE_EXTENSIONS = {
    '.java', '.py', '.js', '.ts', '.jsx', '.tsx', '.kt', '.scala',
    '.xml', '.yaml', '.yml', '.json', '.properties', '.gradle',
    '.sql', '.md', '.txt', '.html', '.css', '.sh', '.bat',
    '.cfg', '.ini', '.toml', '.pom',
}

# Directories to skip
SKIP_DIRS = {
    '.git', '.idea', '.vscode', 'node_modules', '__pycache__',
    'target', 'build', 'dist', '.gradle', 'venv', '.env',
}

# ── Chunking ───────────────────────────────────────────────────────────

def chunk_by_ast(filepath: str, content: str) -> list[dict]:
    """
    Try tree-sitter AST chunking for Java/Python.
    Falls back to sliding window if tree-sitter unavailable or file unsupported.
    """
    ext = Path(filepath).suffix.lower()

    # Try tree-sitter for supported languages
    if ext in ('.java', '.py'):
        try:
            return _treesitter_chunk(filepath, content, ext)
        except Exception:
            pass  # Fall through to sliding window

    # Fallback: sliding window for everything else
    return _sliding_window_chunk(filepath, content)


def _treesitter_chunk(filepath: str, content: str, ext: str) -> list[dict]:
    """Chunk by function/class boundaries using tree-sitter."""
    try:
        import tree_sitter
        from tree_sitter import Language
    except ImportError:
        raise ImportError("tree-sitter not installed")

    # Map extension to language
    lang_map = {'.java': 'java', '.py': 'python'}
    lang_name = lang_map.get(ext)
    if not lang_name:
        raise ValueError(f"Unsupported language: {ext}")

    try:
        import importlib
        ts_lang = importlib.import_module(f"tree_sitter_{lang_name}")
        language = Language(ts_lang.language())
        parser = tree_sitter.Parser(language)
    except Exception:
        raise ImportError(f"tree-sitter-{lang_name} not installed")

    tree = parser.parse(content.encode())
    chunks = []

    # Walk AST for function/class/method nodes
    target_types = {
        'java': ['method_declaration', 'class_declaration', 'constructor_declaration',
                  'interface_declaration', 'enum_declaration'],
        'python': ['function_definition', 'class_definition'],
    }

    def walk(node):
        if node.type in target_types.get(lang_name, []):
            chunk_text = content[node.start_byte:node.end_byte]
            if len(chunk_text.split()) > 10:  # Skip trivially small chunks
                chunks.append({
                    'filepath': filepath,
                    'start_line': node.start_point[0] + 1,
                    'end_line': node.end_point[0] + 1,
                    'type': node.type,
                    'content': chunk_text[:MAX_CHUNK_TOKENS * 4],  # Rough char limit
                })
        for child in node.children:
            walk(child)

    walk(tree.root_node)

    # If AST produced no chunks (e.g., top-level code), fall back
    if not chunks:
        return _sliding_window_chunk(filepath, content)

    return chunks


def _sliding_window_chunk(filepath: str, content: str) -> list[dict]:
    """Fallback chunking: sliding window with overlap."""
    words = content.split()
    chunks = []

    if len(words) <= MAX_CHUNK_TOKENS:
        chunks.append({
            'filepath': filepath,
            'start_line': 1,
            'end_line': content.count('\n') + 1,
            'type': 'sliding_window',
            'content': content,
        })
        return chunks

    step = MAX_CHUNK_TOKENS - OVERLAP_TOKENS
    for i in range(0, len(words), step):
        chunk_words = words[i:i + MAX_CHUNK_TOKENS]
        chunk_text = ' '.join(chunk_words)

        # Estimate line numbers
        prefix = ' '.join(words[:i])
        start_line = prefix.count('\n') + 1
        end_line = start_line + chunk_text.count('\n')

        chunks.append({
            'filepath': filepath,
            'start_line': start_line,
            'end_line': end_line,
            'type': 'sliding_window',
            'content': chunk_text,
        })

    return chunks


# ── File Discovery ─────────────────────────────────────────────────────

def discover_files(project_root: str) -> list[str]:
    """Find all indexable files in project."""
    files = []
    for dirpath, dirnames, filenames in os.walk(project_root):
        # Skip excluded directories
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]

        for fname in filenames:
            if Path(fname).suffix.lower() in CODE_EXTENSIONS:
                files.append(os.path.join(dirpath, fname))
    return files


def load_mtimes() -> dict:
    """Load saved file modification times."""
    if MTIME_FILE.exists():
        return json.loads(MTIME_FILE.read_text())
    return {}


def save_mtimes(mtimes: dict):
    """Save file modification times."""
    MTIME_FILE.write_text(json.dumps(mtimes, indent=2))


def get_changed_files(files: list[str], old_mtimes: dict) -> tuple[list[str], list[str]]:
    """Determine which files are new/changed vs unchanged."""
    changed = []
    unchanged = []
    for f in files:
        current_mtime = str(os.path.getmtime(f))
        if old_mtimes.get(f) != current_mtime:
            changed.append(f)
        else:
            unchanged.append(f)
    return changed, unchanged


# ── Index Building ─────────────────────────────────────────────────────

class CodebaseIndex:
    def __init__(self, project_root: str):
        self.project_root = os.path.abspath(project_root)
        self.chunks: list[dict] = []
        self.embeddings: Optional[np.ndarray] = None
        self.faiss_index: Optional[faiss.IndexFlatIP] = None
        self.bm25: Optional[BM25Okapi] = None
        self.embedder = None

    def _load_embedder(self):
        if self.embedder is None:
            print("  Loading embedding model (CPU)...")
            self.embedder = SentenceTransformer(EMBED_MODEL, device='cpu')
        return self.embedder

    def build(self, force_reindex: bool = False):
        """Build or incrementally update the index."""
        INDEX_DIR.mkdir(parents=True, exist_ok=True)

        files = discover_files(self.project_root)
        print(f"  Found {len(files)} indexable files")

        if not force_reindex and CHUNKS_FILE.exists():
            return self._incremental_update(files)

        return self._full_build(files)

    def _full_build(self, files: list[str]):
        """Build index from scratch."""
        print("  Building full index...")
        self.chunks = []
        mtimes = {}

        for filepath in files:
            try:
                content = Path(filepath).read_text(encoding='utf-8', errors='ignore')
                file_chunks = chunk_by_ast(filepath, content)
                self.chunks.extend(file_chunks)
                mtimes[filepath] = str(os.path.getmtime(filepath))
            except Exception as e:
                print(f"    ⚠ Skipping {filepath}: {e}")

        print(f"  Chunked into {len(self.chunks)} chunks")

        # Embed
        self._embed_chunks()

        # Build FAISS
        self._build_faiss()

        # Build BM25
        self._build_bm25()

        # Save everything
        self._save(mtimes)
        print(f"  ✓ Index built and saved to {INDEX_DIR}")

    def _incremental_update(self, files: list[str]):
        """Only re-index changed files."""
        old_mtimes = load_mtimes()
        changed, unchanged = get_changed_files(files, old_mtimes)

        if not changed:
            print("  No files changed. Loading existing index.")
            self._load()
            return

        print(f"  {len(changed)} files changed, {len(unchanged)} unchanged")

        # Load existing chunks, remove chunks from changed files
        self._load()
        self.chunks = [c for c in self.chunks if c['filepath'] not in set(changed)]

        # Re-chunk changed files
        mtimes = load_mtimes()
        for filepath in changed:
            try:
                content = Path(filepath).read_text(encoding='utf-8', errors='ignore')
                file_chunks = chunk_by_ast(filepath, content)
                self.chunks.extend(file_chunks)
                mtimes[filepath] = str(os.path.getmtime(filepath))
            except Exception as e:
                print(f"    ⚠ Skipping {filepath}: {e}")

        # Remove chunks for deleted files
        existing_files = set(files)
        self.chunks = [c for c in self.chunks if c['filepath'] in existing_files]

        print(f"  Total chunks after update: {len(self.chunks)}")

        # Re-embed and rebuild indices
        self._embed_chunks()
        self._build_faiss()
        self._build_bm25()
        self._save(mtimes)
        print(f"  ✓ Index updated incrementally")

    def _embed_chunks(self):
        """Compute embeddings for all chunks."""
        embedder = self._load_embedder()
        texts = [c['content'] for c in self.chunks]

        print(f"  Embedding {len(texts)} chunks (CPU, batch_size={BATCH_SIZE})...")
        self.embeddings = embedder.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            normalize_embeddings=True,  # For cosine similarity via inner product
        )

    def _build_faiss(self):
        """Build FAISS flat inner-product index."""
        self.faiss_index = faiss.IndexFlatIP(EMBED_DIM)
        self.faiss_index.add(self.embeddings.astype(np.float32))
        print(f"  ✓ FAISS index: {self.faiss_index.ntotal} vectors")

    def _build_bm25(self):
        """Build BM25 sparse index."""
        tokenized = [c['content'].lower().split() for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized)
        print(f"  ✓ BM25 index: {len(tokenized)} documents")

    def _save(self, mtimes: dict):
        """Persist index to disk."""
        # Save chunks
        CHUNKS_FILE.write_text(json.dumps(self.chunks, indent=2))

        # Save FAISS
        faiss.write_index(self.faiss_index, str(FAISS_FILE))

        # Save BM25 corpus
        corpus = [c['content'] for c in self.chunks]
        BM25_FILE.write_text(json.dumps(corpus))

        # Save mtimes
        save_mtimes(mtimes)

    def _load(self):
        """Load index from disk."""
        if CHUNKS_FILE.exists():
            self.chunks = json.loads(CHUNKS_FILE.read_text())
        if FAISS_FILE.exists():
            self.faiss_index = faiss.read_index(str(FAISS_FILE))
        if BM25_FILE.exists():
            corpus = json.loads(BM25_FILE.read_text())
            tokenized = [doc.lower().split() for doc in corpus]
            self.bm25 = BM25Okapi(tokenized)

    def search_dense(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """FAISS dense search."""
        embedder = self._load_embedder()
        q_embed = embedder.encode([query], normalize_embeddings=True).astype(np.float32)
        scores, indices = self.faiss_index.search(q_embed, top_k)
        return [(int(idx), float(score)) for idx, score in zip(indices[0], scores[0]) if idx >= 0]

    def search_sparse(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """BM25 sparse search."""
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[-top_k:][::-1]
        return [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]


# ── CLI ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Index a codebase for RAG retrieval")
    parser.add_argument("project_root", help="Path to the project to index")
    parser.add_argument("--reindex", action="store_true", help="Force full reindex")
    parser.add_argument("--query", help="Test query against the index")
    args = parser.parse_args()

    print(f"{'='*60}")
    print(f"  RAG INDEXER — Phase 9.1")
    print(f"{'='*60}")
    print(f"  Project: {args.project_root}")

    index = CodebaseIndex(args.project_root)
    index.build(force_reindex=args.reindex)

    if args.query:
        print(f"\n  Test query: '{args.query}'")
        dense = index.search_dense(args.query, top_k=5)
        sparse = index.search_sparse(args.query, top_k=5)
        print(f"\n  Dense (FAISS) results:")
        for idx, score in dense:
            chunk = index.chunks[idx]
            print(f"    [{score:.3f}] {chunk['filepath']}:{chunk['start_line']}-{chunk['end_line']}")
        print(f"\n  Sparse (BM25) results:")
        for idx, score in sparse:
            chunk = index.chunks[idx]
            print(f"    [{score:.3f}] {chunk['filepath']}:{chunk['start_line']}-{chunk['end_line']}")


if __name__ == "__main__":
    main()
