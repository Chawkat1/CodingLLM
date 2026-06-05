# Run: python phase1_discover.py
# Depends on: nothing (first phase)
# Requires: pip install requests | env: GITHUB_TOKEN

import json
import os
import time
from pathlib import Path

import requests

BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
SOURCES_PATH = DATA_DIR / "sources.jsonl"

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
if not GITHUB_TOKEN:
    raise RuntimeError("Set GITHUB_TOKEN environment variable before running.")

HEADERS = {
    "Authorization": f"Bearer {GITHUB_TOKEN}",
    "Accept": "application/vnd.github.v3+json",
    "X-GitHub-Api-Version": "2022-11-28",
}

PERMITTED_LICENSES = {"apache-2.0", "mit", "bsd-3-clause", "bsd-2-clause"}
MIN_STARS      = 50
MIN_JAVA_FILES = 10
PUSHED_AFTER   = "2023-01-01"
TARGET_MAX     = 500
TARGET_MIN     = 300


def _wait_for_rate_limit(resp: requests.Response) -> None:
    remaining = int(resp.headers.get("X-RateLimit-Remaining", 30))
    if remaining < 5:
        reset = int(resp.headers.get("X-RateLimit-Reset", time.time() + 60))
        wait  = max(reset - time.time() + 5, 10)
        print(f"  Rate limit low ({remaining} remaining) — sleeping {wait:.0f}s")
        time.sleep(wait)


def gh_get(url: str, params: dict | None = None) -> requests.Response:
    """GET with automatic rate-limit backoff and connection-error retry."""
    while True:
        try:
            resp = requests.get(url, headers=HEADERS, params=params, timeout=60)
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
            print(f"  Network error ({exc.__class__.__name__}) — retrying in 15s")
            time.sleep(15)
            continue
        if resp.status_code == 429 or (
            resp.status_code == 403 and "rate limit" in resp.text.lower()
        ):
            reset = int(resp.headers.get("X-RateLimit-Reset", time.time() + 60))
            wait  = max(reset - time.time() + 5, 30)
            print(f"  Rate-limited — sleeping {wait:.0f}s")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp


def count_java_files_in_main(owner: str, repo: str, default_branch: str) -> int:
    """Count .java files under src/main/java/ via GitHub Trees API."""
    try:
        resp = gh_get(
            f"https://api.github.com/repos/{owner}/{repo}/git/trees/{default_branch}",
            params={"recursive": "1"},
        )
        data = resp.json()
        if data.get("truncated"):
            # Very large repo — conservatively assume it passes
            return 999
        return sum(
            1 for item in data.get("tree", [])
            if item["type"] == "blob"
            and "src/main/java/" in item["path"]
            and item["path"].endswith(".java")
        )
    except Exception as exc:
        print(f"    Trees API error for {owner}/{repo}: {exc}")
        return 0


def search_repos(query: str, max_pages: int = 10) -> list[dict]:
    results: list[dict] = []
    for page in range(1, max_pages + 1):
        resp = gh_get(
            "https://api.github.com/search/repositories",
            params={
                "q": query, "sort": "stars", "order": "desc",
                "per_page": 100, "page": page,
            },
        )
        data  = resp.json()
        items = data.get("items", [])
        if not items:
            break
        results.extend(items)
        print(f"  Page {page}: +{len(items)} (running total {len(results)}, "
              f"API reports ~{data.get('total_count', '?')} matching)")
        _wait_for_rate_limit(resp)
        time.sleep(2)
        if len(items) < 100:
            break
    return results


def main() -> None:
    print("=" * 70)
    print("  PHASE 1 — GitHub Repository Discovery")
    print("=" * 70)

    # Three topic queries; deduplicated by repo ID afterward
    queries = [
        (f"language:java topic:spring-boot stars:>={MIN_STARS} "
         f"pushed:>{PUSHED_AFTER} fork:false archived:false"),
        (f"language:java topic:springboot stars:>={MIN_STARS} "
         f"pushed:>{PUSHED_AFTER} fork:false archived:false"),
        (f"language:java topic:spring-boot-starter stars:>={MIN_STARS} "
         f"pushed:>{PUSHED_AFTER} fork:false archived:false"),
    ]

    seen_ids:   set[int]  = set()
    candidates: list[dict] = []

    for q in queries:
        print(f"\nQuery: {q}")
        for item in search_repos(q):
            if item["id"] not in seen_ids:
                seen_ids.add(item["id"])
                candidates.append(item)

    print(f"\nRaw candidates after dedup: {len(candidates)}")

    # License filter
    license_filtered = [
        item for item in candidates
        if (item.get("license") or {}).get("spdx_id", "").lower() in PERMITTED_LICENSES
    ]
    print(f"After license filter:       {len(license_filtered)}")

    # Java file count check (Trees API) + save
    saved: list[dict] = []
    print(f"\nChecking Java file counts (Trees API) ...")

    with open(SOURCES_PATH, "w", encoding="utf-8") as fout:
        for i, item in enumerate(license_filtered):
            if len(saved) >= TARGET_MAX:
                break

            owner  = item["owner"]["login"]
            repo   = item["name"]
            branch = item.get("default_branch", "main")
            print(f"  [{i+1}/{len(license_filtered)}] {owner}/{repo} ...", end=" ", flush=True)

            n = count_java_files_in_main(owner, repo, branch)
            print(f"{n} java files")

            if n < MIN_JAVA_FILES:
                continue

            record = {
                "owner":           owner,
                "repo":            repo,
                "full_name":       item["full_name"],
                "clone_url":       item["clone_url"],
                "html_url":        item["html_url"],
                "stars":           item["stargazers_count"],
                "license":         (item.get("license") or {}).get("spdx_id", ""),
                "pushed_at":       item.get("pushed_at", ""),
                "default_branch":  branch,
                "java_file_count": n,
                "description":     item.get("description", "") or "",
            }
            fout.write(json.dumps(record) + "\n")
            saved.append(record)
            time.sleep(1)  # polite pause between Trees API calls

    print(f"\n{'='*70}")
    print(f"  Saved: {len(saved)} repositories -> {SOURCES_PATH}")
    if len(saved) < TARGET_MIN:
        print(f"  WARNING: only {len(saved)} repos found (target {TARGET_MIN}–{TARGET_MAX}).")
        print("  Consider lowering MIN_STARS or adding more topic queries.")
    print("  Next step: python phase2_extract.py")


if __name__ == "__main__":
    main()
