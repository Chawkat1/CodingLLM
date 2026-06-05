# Run: python phase5_verify.py
# Depends on: phase4_synthesize.py (data/instruction_pairs.jsonl must exist)
# Requires: JDK 17+, Maven 3.x installed and on PATH, ANTHROPIC_API_KEY
# Optional env: TEACHER_MODEL (default: claude-sonnet-4-6)
# First run: Maven downloads ~150MB of Spring Boot dependencies (cached in ~/.m2)

import json
import os
import re
import sys
import time
from pathlib import Path
import subprocess

import anthropic

BASE_DIR       = Path(__file__).parent
DATA_DIR       = BASE_DIR / "data"
SANDBOX_DIR    = DATA_DIR / "sandbox"
SANDBOX_SRC    = SANDBOX_DIR / "src" / "main" / "java" / "com" / "sandbox"
SANDBOX_CLS    = SANDBOX_DIR / "target" / "classes"
PAIRS_IN       = DATA_DIR / "instruction_pairs.jsonl"
VERIFIED_OUT   = DATA_DIR / "verified_pairs.jsonl"
CHECKPOINT     = DATA_DIR / ".phase5_checkpoint.txt"
CLASSPATH_FILE = SANDBOX_DIR / "target" / "classpath.txt"

TEACHER_MODEL   = os.environ.get("TEACHER_MODEL", "claude-sonnet-4-6")
COMPILE_TIMEOUT = 30   # seconds per javac invocation

client = anthropic.Anthropic()

PKG_RE = re.compile(r"^\s*package\s+[\w.]+\s*;", re.MULTILINE)


def find_mvn() -> str:
    return "mvn.cmd" if sys.platform == "win32" else "mvn"


def setup_sandbox() -> None:
    pom = SANDBOX_DIR / "pom.xml"
    if not pom.exists():
        raise FileNotFoundError(
            f"{pom} not found.\n"
            "Create data/sandbox/pom.xml before running this script."
        )
    SANDBOX_SRC.mkdir(parents=True, exist_ok=True)
    SANDBOX_CLS.mkdir(parents=True, exist_ok=True)


def resolve_classpath() -> str:
    """Run `mvn dependency:build-classpath` once; cache result to file."""
    if CLASSPATH_FILE.exists():
        cp = CLASSPATH_FILE.read_text(encoding="utf-8").strip()
        if cp:
            print(f"  Classpath loaded from cache.")
            return cp

    print("  Resolving Maven dependencies (first run — may take several minutes) ...")
    mvn = find_mvn()
    result = subprocess.run(
        [mvn, "dependency:build-classpath",
         f"-Dmdep.outputFile={CLASSPATH_FILE}",
         "--no-transfer-progress", "-q"],
        cwd=str(SANDBOX_DIR),
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Maven failed to resolve dependencies:\n{result.stderr}"
        )
    cp = CLASSPATH_FILE.read_text(encoding="utf-8").strip()
    print(f"  Classpath resolved ({len(cp)} chars).")
    return cp


def find_lombok_jar() -> str | None:
    """Find lombok jar in ~/.m2 to enable annotation processing."""
    m2 = Path.home() / ".m2" / "repository" / "org" / "projectlombok" / "lombok"
    if not m2.exists():
        return None
    for ver_dir in sorted(m2.iterdir(), reverse=True):
        for jar in ver_dir.glob("lombok-*.jar"):
            if "sources" not in jar.name and "javadoc" not in jar.name:
                return str(jar)
    return None


def prepare_code(code: str) -> str:
    """Replace original package declaration with com.sandbox."""
    code_no_pkg = PKG_RE.sub("", code, count=1)
    return f"package com.sandbox;\n\n{code_no_pkg}"


def sanitize_class_name(name: str | None) -> str:
    if not name:
        return "Snippet"
    return re.sub(r"[^A-Za-z0-9_$]", "_", name) or "Snippet"


def compile_code(code: str, class_name: str, classpath: str,
                 lombok_jar: str | None) -> tuple[bool, str]:
    """
    Write code to sandbox, run javac, return (success, stderr).
    Clears any previous .java files first to avoid stale class conflicts.
    """
    for f in SANDBOX_SRC.glob("*.java"):
        f.unlink(missing_ok=True)

    java_file = SANDBOX_SRC / f"{class_name}.java"
    java_file.write_text(code, encoding="utf-8")

    sep = ";" if sys.platform == "win32" else ":"
    cp  = f"{classpath}{sep}{SANDBOX_CLS}"

    cmd = ["javac", "-source", "17", "--release", "17",
           "-cp", cp, "-d", str(SANDBOX_CLS), str(java_file)]

    if lombok_jar:
        cmd += ["-processorpath", lombok_jar]

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=COMPILE_TIMEOUT
        )
        return result.returncode == 0, result.stderr
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"


def is_only_missing_symbols(stderr: str) -> bool:
    """
    Return True when every error line is "cannot find symbol" or a missing
    package import — meaning the code structure is valid Spring Boot but
    references project-specific types we don't have.
    """
    error_lines = [l for l in stderr.splitlines() if ": error:" in l]
    if not error_lines:
        return False
    soft_patterns = ("cannot find symbol", "package ", "cannot access ")
    return all(any(p in l for p in soft_patterns) for l in error_lines)


def repair_with_teacher(instruction: str, code: str, error: str) -> str | None:
    """Ask the teacher model to fix compilation errors once."""
    prompt = (
        "The following Spring Boot Java code has compilation errors.\n"
        "Fix ONLY the compilation errors — do not change the logic or structure.\n"
        "Return ONLY the corrected Java code, no explanation.\n\n"
        f"Developer request:\n{instruction}\n\n"
        f"Code:\n```java\n{code}\n```\n\n"
        f"Compilation error:\n```\n{error[:2000]}\n```\n\n"
        "Fixed code:"
    )
    try:
        resp = client.messages.create(
            model=TEACHER_MODEL,
            max_tokens=2048,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.content[0].text.strip()
        # Strip markdown fences if present
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
        return text.strip() or None
    except Exception as exc:
        print(f"    Repair error: {exc}")
        return None


def main() -> None:
    print("=" * 70)
    print("  PHASE 5 — Compilation Verification (javac + teacher repair)")
    print("=" * 70)

    if not PAIRS_IN.exists():
        raise FileNotFoundError(
            f"{PAIRS_IN} not found. Run phase4_synthesize.py first."
        )

    setup_sandbox()
    classpath  = resolve_classpath()
    lombok_jar = find_lombok_jar()
    if lombok_jar:
        print(f"  Lombok annotation processor: {lombok_jar}")
    else:
        print("  Lombok jar not found — Lombok-annotated code will be soft_verified.")

    pairs = [
        json.loads(line)
        for line in PAIRS_IN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"  Pairs to verify: {len(pairs):,}")

    done_ids: set[str] = set()
    if CHECKPOINT.exists():
        done_ids = set(CHECKPOINT.read_text(encoding="utf-8").splitlines())
        print(f"  Resuming: {len(done_ids):,} already processed")

    counts = {"verified": 0, "soft_verified": 0, "repaired": 0, "discarded": 0}

    with open(VERIFIED_OUT, "a", encoding="utf-8") as fout, \
         open(CHECKPOINT, "a", encoding="utf-8") as ckpt:

        for i, pair in enumerate(pairs):
            cid = pair["chunk_id"]
            if cid in done_ids:
                continue

            if i % 250 == 0 and i > 0:
                total = sum(counts.values())
                if total:
                    pass_n    = counts["verified"] + counts["soft_verified"] + counts["repaired"]
                    pass_rate = pass_n / total
                    print(f"  [{i}/{len(pairs)}]  "
                          f"pass={pass_rate:.0%}  "
                          f"verified={counts['verified']}  "
                          f"soft={counts['soft_verified']}  "
                          f"repaired={counts['repaired']}  "
                          f"discarded={counts['discarded']}")
                    if pass_rate < 0.40 and total > 200:
                        print("\n  STOP: pass rate < 40% after 200+ samples.")
                        print("  Check sandbox setup (pom.xml, JDK version, Maven).")
                        break

            code       = pair["output"]
            class_name = sanitize_class_name(pair["metadata"].get("class_name"))
            prepared   = prepare_code(code)

            ok, stderr = compile_code(prepared, class_name, classpath, lombok_jar)

            if ok:
                status     = "verified"
                final_code = prepared
            elif is_only_missing_symbols(stderr):
                # Valid Spring Boot structure, just references project-specific types
                status     = "soft_verified"
                final_code = prepared
            else:
                # Syntax or semantic error — attempt teacher repair once
                fixed = repair_with_teacher(pair["instruction"], prepared, stderr)
                if fixed:
                    fixed_prepared = prepare_code(fixed)
                    ok2, stderr2   = compile_code(
                        fixed_prepared, class_name, classpath, lombok_jar
                    )
                    if ok2:
                        status     = "repaired"
                        final_code = fixed_prepared
                    elif is_only_missing_symbols(stderr2):
                        status     = "soft_verified"
                        final_code = fixed_prepared
                    else:
                        status     = "discarded"
                        final_code = prepared
                    time.sleep(0.3)
                else:
                    status     = "discarded"
                    final_code = prepared

            counts[status] += 1
            ckpt.write(cid + "\n")
            ckpt.flush()

            if status != "discarded":
                out_pair = {
                    "chunk_id":    cid,
                    "instruction": pair["instruction"],
                    "input":       pair["input"],
                    "output":      final_code,
                    "metadata": {
                        **pair["metadata"],
                        "verified": status,
                    },
                }
                fout.write(json.dumps(out_pair) + "\n")
                fout.flush()

    total  = sum(counts.values())
    pass_n = counts["verified"] + counts["soft_verified"] + counts["repaired"]
    print(f"\n{'='*70}")
    print(f"  verified      : {counts['verified']:,}")
    print(f"  soft_verified : {counts['soft_verified']:,}")
    print(f"  repaired      : {counts['repaired']:,}")
    print(f"  discarded     : {counts['discarded']:,}")
    print(f"  pass rate     : {pass_n/total:.1%}" if total else "  pass rate: n/a")
    print(f"  Saved to: {VERIFIED_OUT}")
    print("  Next step: python phase6_decontaminate.py")


if __name__ == "__main__":
    main()
