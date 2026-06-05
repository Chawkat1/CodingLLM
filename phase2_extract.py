# Run: python phase2_extract.py
# Depends on: phase1_discover.py (data/sources.jsonl must exist)
# Requires: pip install gitpython tree-sitter tree-sitter-java
# NOTE (Windows): run  git config --system core.longpaths true  first to avoid MAX_PATH errors

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import tree_sitter_java as tsjava
from tree_sitter import Language, Parser

BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
REPOS_DIR  = DATA_DIR / "repos"
SOURCES    = DATA_DIR / "sources.jsonl"
CHUNKS_OUT = DATA_DIR / "chunks_raw.jsonl"

REPOS_DIR.mkdir(parents=True, exist_ok=True)

MIN_CHUNK_LINES     = 30
MAX_CHUNK_LINES     = 800
MAX_CLASS_LINES     = 300   # full-class chunks only for smaller classes
MIN_METHOD_LINES    = 5

TS_PARSER = Parser(Language(tsjava.language()))

CONFIG_NAMES = {
    "pom.xml",
    "application.yml",
    "application.yaml",
    "application.properties",
    "application-dev.yml",
    "application-prod.yml",
    "application-dev.properties",
    "application-prod.properties",
}


# ── Tree-sitter utilities ───────────────────────────────────────────────

def _text(node, src: bytes) -> str:
    return src[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _first_child(node, *types: str):
    for c in node.children:
        if c.type in types:
            return c
    return None


def _get_annotations(node, src: bytes) -> list[str]:
    """Return annotation strings from a node's modifiers child."""
    for child in node.children:
        if child.type == "modifiers":
            return [
                _text(m, src) for m in child.children
                if m.type in ("marker_annotation", "annotation")
            ]
    return []


# ── Chunk extraction ────────────────────────────────────────────────────

def extract_chunks(file_path: Path, source_repo: str) -> list[dict]:
    """Parse a .java file with tree-sitter and yield compilable chunks."""
    try:
        src_bytes = file_path.read_bytes()
    except Exception:
        return []

    src_text  = src_bytes.decode("utf-8", errors="replace")
    file_lines = src_text.count("\n") + 1

    if file_lines < MIN_CHUNK_LINES or file_lines > 800:
        return []

    try:
        tree = TS_PARSER.parse(src_bytes)
    except Exception:
        return []

    root = tree.root_node

    pkg_text     = ""
    import_lines: list[str] = []

    for child in root.children:
        if child.type == "package_declaration":
            pkg_text = _text(child, src_bytes)
        elif child.type == "import_declaration":
            import_lines.append(_text(child, src_bytes))

    header = pkg_text + "\n\n" + "\n".join(import_lines) + "\n\n"
    chunks: list[dict] = []
    rel_path = str(file_path.relative_to(BASE_DIR))

    for child in root.children:
        if child.type == "class_declaration":
            _process_class(child, src_bytes, header, rel_path, source_repo, chunks)

    return chunks


def _process_class(
    class_node,
    src_bytes: bytes,
    header: str,
    file_path: str,
    source_repo: str,
    chunks: list[dict],
) -> None:
    class_name = None
    for c in class_node.children:
        if c.type == "identifier":
            class_name = _text(c, src_bytes)
            break
    if not class_name:
        return

    class_body = _first_child(class_node, "class_body")
    if class_body is None:
        return

    annotations = _get_annotations(class_node, src_bytes)

    # Class header = everything from class start up to and including the opening {
    class_header_text = src_bytes[
        class_node.start_byte : class_body.start_byte + 1
    ].decode("utf-8", errors="replace")

    # ── Method-level chunks ─────────────────────────────────────────────
    for member in class_body.children:
        if member.type not in ("method_declaration", "constructor_declaration"):
            continue

        method_text  = _text(member, src_bytes)
        method_lines = method_text.count("\n") + 1
        if method_lines < MIN_METHOD_LINES:
            continue

        method_annotations = _get_annotations(member, src_bytes)

        method_name = None
        for mc in member.children:
            if mc.type == "identifier":
                method_name = _text(mc, src_bytes)
                break

        # Build compilable unit: package + imports + class_header{ + method + }
        code = f"{header}{class_header_text}\n\n{method_text}\n\n}}"
        total_lines = code.count("\n") + 1

        if not (MIN_CHUNK_LINES <= total_lines <= MAX_CHUNK_LINES):
            continue

        chunk_id = hashlib.sha256(code.encode()).hexdigest()[:16]
        chunks.append({
            "chunk_id":    chunk_id,
            "chunk_type":  "method",
            "source_repo": source_repo,
            "file_path":   file_path,
            "class_name":  class_name,
            "method_name": method_name,
            "annotations": annotations + method_annotations,
            "code":        code,
            "raw_code":    method_text,
            "line_count":  total_lines,
        })

    # ── Full-class chunk (only for smaller classes) ─────────────────────
    full_class  = _text(class_node, src_bytes)
    class_lines = full_class.count("\n") + 1

    if class_lines > MAX_CLASS_LINES:
        return

    full_code   = f"{header}{full_class}"
    total_lines = full_code.count("\n") + 1

    if not (MIN_CHUNK_LINES <= total_lines <= MAX_CHUNK_LINES):
        return

    chunk_id = hashlib.sha256(full_code.encode()).hexdigest()[:16]
    chunks.append({
        "chunk_id":    chunk_id,
        "chunk_type":  "class",
        "source_repo": source_repo,
        "file_path":   file_path,
        "class_name":  class_name,
        "method_name": None,
        "annotations": annotations,
        "code":        full_code,
        "raw_code":    full_class,
        "line_count":  total_lines,
    })


def extract_config_chunk(file_path: Path, source_repo: str) -> dict | None:
    """Treat pom.xml / application.yml / .properties as a config chunk."""
    try:
        text = file_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

    line_count = text.count("\n") + 1
    if line_count < 5 or line_count > 200:
        return None

    chunk_id = hashlib.sha256(text.encode()).hexdigest()[:16]
    return {
        "chunk_id":    chunk_id,
        "chunk_type":  "config",
        "source_repo": source_repo,
        "file_path":   str(file_path.relative_to(BASE_DIR)),
        "class_name":  None,
        "method_name": None,
        "annotations": [],
        "code":        text,
        "raw_code":    text,
        "line_count":  line_count,
    }


# ── Git clone ───────────────────────────────────────────────────────────

def clone_repo(clone_url: str, repo_dir: Path) -> bool:
    if repo_dir.exists() and (repo_dir / ".git").exists():
        return True  # already cloned
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    try:
        subprocess.run(
            ["git", "clone", "--depth=1", "--quiet", clone_url, str(repo_dir)],
            timeout=120,
            check=True,
            capture_output=True,
        )
        return True
    except Exception as exc:
        print(f"    clone failed: {exc}")
        return False


# ── Main ────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 70)
    print("  PHASE 2 — Repository Cloning & Chunk Extraction")
    print("=" * 70)

    if not SOURCES.exists():
        raise FileNotFoundError(f"{SOURCES} not found. Run phase1_discover.py first.")

    sources = [
        json.loads(line)
        for line in SOURCES.read_text(encoding="utf-8").splitlines()
    ]
    print(f"  Repos to process: {len(sources)}")

    # Resume support: determine which repos were already fully processed
    processed_repos: set[str] = set()
    seen_chunk_ids:  set[str] = set()

    if CHUNKS_OUT.exists():
        for line in CHUNKS_OUT.read_text(encoding="utf-8").splitlines():
            try:
                obj = json.loads(line)
                seen_chunk_ids.add(obj["chunk_id"])
                processed_repos.add(obj["source_repo"])
            except Exception:
                pass
        print(f"  Resuming: {len(seen_chunk_ids)} chunks from "
              f"{len(processed_repos)} repos already saved")

    total_chunks = len(seen_chunk_ids)

    with open(CHUNKS_OUT, "a", encoding="utf-8") as fout:
        for i, meta in enumerate(sources):
            full_name = meta["full_name"]
            if full_name in processed_repos:
                continue

            clone_url = meta["clone_url"]
            repo_dir  = REPOS_DIR / full_name.replace("/", "__")

            print(f"  [{i+1}/{len(sources)}] {full_name} ...", end=" ", flush=True)

            if not clone_repo(clone_url, repo_dir):
                print("SKIP")
                continue

            repo_chunks: list[dict] = []

            # Java source files — search all src/main/java dirs (handles multi-module repos)
            src_roots = list(repo_dir.rglob("src/main/java"))
            for src_main in src_roots:
                if not src_main.is_dir():
                    continue
                for java_file in src_main.rglob("*.java"):
                    parts = java_file.parts
                    if any(p in {"generated", "generated-sources", "test"} for p in parts):
                        continue
                    for chunk in extract_chunks(java_file, full_name):
                        if chunk["chunk_id"] not in seen_chunk_ids:
                            seen_chunk_ids.add(chunk["chunk_id"])
                            repo_chunks.append(chunk)

            # Config files
            for cfg_name in CONFIG_NAMES:
                for cfg_file in repo_dir.rglob(cfg_name):
                    if "test" in str(cfg_file).lower():
                        continue
                    chunk = extract_config_chunk(cfg_file, full_name)
                    if chunk and chunk["chunk_id"] not in seen_chunk_ids:
                        seen_chunk_ids.add(chunk["chunk_id"])
                        repo_chunks.append(chunk)

            for chunk in repo_chunks:
                fout.write(json.dumps(chunk) + "\n")

            total_chunks += len(repo_chunks)
            print(f"{len(repo_chunks)} chunks (running total {total_chunks})")

    print(f"\n{'='*70}")
    print(f"  Total chunks: {total_chunks:,} -> {CHUNKS_OUT}")
    print("  Next step: python phase3_dedup.py")


if __name__ == "__main__":
    main()
