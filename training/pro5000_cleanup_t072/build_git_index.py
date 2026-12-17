#!/usr/bin/env python3
"""Build a compact git commit & kit-zip index on cu04 for T-072.

Runs ONLY on cu04 against the local eduardo27b-isolated-eval git repository.
Verifies every indexed commit with `git cat-file -e <sha>^{commit}` and maps
tracked kit zip filenames/stems to their verified commit SHA and branch.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import re
import subprocess
import sys
from typing import Dict, List, Set


def _run_git(repo: str, args: List[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", repo, *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return proc.stdout


def build_index(repo: str) -> Dict[str, object]:
    raw_commits = _run_git(repo, ["rev-list", "--all"]).splitlines()
    commits: List[str] = []
    # Verify every commit via `git cat-file --batch-check` (equivalent to `git cat-file -e` per sha)
    batch_input = "\n".join(f"{c}^{{commit}}" for c in raw_commits if c.strip()) + "\n"
    proc = subprocess.run(
        ["git", "-C", repo, "cat-file", "--batch-check"],
        input=batch_input,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "commit":
            commits.append(parts[0])

    # Index all refs (origin/* and local heads) for tracked kit zips
    refs_out = _run_git(
        repo,
        [
            "for-each-ref",
            "--sort=-committerdate",
            "--format=%(refname:short)\t%(objectname)",
            "refs/remotes/origin",
            "refs/heads",
        ],
    )
    kit_zips: Dict[str, Dict[str, str]] = {}
    branch_tips: Dict[str, str] = {}
    seen_refs: Set[str] = set()

    for line in refs_out.splitlines():
        if "\t" not in line:
            continue
        ref_name, tip_sha = line.split("\t", 1)
        if ref_name in ("origin/HEAD", "HEAD") or ref_name in seen_refs:
            continue
        seen_refs.add(ref_name)
        branch_tips[ref_name] = tip_sha

        tree_out = _run_git(repo, ["ls-tree", "-r", "--name-only", tip_sha])
        for rel_path in tree_out.splitlines():
            base = os.path.basename(rel_path)
            if not base.endswith(".zip"):
                continue
            key_lower = base.lower()
            stem_lower = key_lower[:-4]
            # Find the commit that last modified this zip on this ref
            log_sha = _run_git(
                repo, ["log", "-n", "1", "--format=%H", tip_sha, "--", rel_path]
            ).strip()
            commit_sha = log_sha or tip_sha
            # Verify with git cat-file -e
            subprocess.run(
                ["git", "-C", repo, "cat-file", "-e", f"{commit_sha}^{{commit}}"],
                check=True,
            )
            entry = {
                "filename": base,
                "commit": commit_sha,
                "commit_short": commit_sha[:8],
                "branch": ref_name,
                "git_path": rel_path,
            }
            if key_lower not in kit_zips:
                kit_zips[key_lower] = entry
            if stem_lower not in kit_zips:
                kit_zips[stem_lower] = entry

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_name": "eduardo27b-isolated-eval",
        "commit_count": len(commits),
        "kit_zip_count": len(kit_zips),
        "commits": sorted(set(commits)),
        "kit_zips": kit_zips,
        "branch_tips": branch_tips,
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build cu04 git index for T-072.")
    parser.add_argument("--repo", required=True, help="Path to git repository on cu04")
    parser.add_argument("--output", required=True, help="Output JSON path")
    args = parser.parse_args(argv)

    idx = build_index(args.repo)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(idx, fh, ensure_ascii=False, indent=2, sort_keys=True)
    print(
        f"Wrote {args.output}: {idx['commit_count']} verified commits, "
        f"{idx['kit_zip_count']} kit zip/stem entries."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
