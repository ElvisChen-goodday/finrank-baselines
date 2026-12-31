#!/usr/bin/env python3
"""Mutation-test the README bindings in verify_results.py.

Each mutation changes one README claim or table cell and must make
verify_results.check_readme() fail.  Runs in memory; no files are written.

    python selftest_verify.py
"""
import contextlib
import io
import sys

import verify_results as vr


# (description, old_text, new_text)
MUTATIONS = [
    (
        "§2 main table R@10 60.94 -> 60.95",
        "| **+ metadata filter (ticker / year / doc_type)** | **60.94** | 43.34 |",
        "| **+ metadata filter (ticker / year / doc_type)** | **60.95** | 43.34 |",
    ),
    (
        "§2 main table R@10 70.33 -> 70.39",
        "| swap reranker → Qwen3-Reranker-0.6B, depth 50, α=0.75 | **70.33** | 50.81 |",
        "| swap reranker → Qwen3-Reranker-0.6B, depth 50, α=0.75 | **70.39** | 50.81 |",
    ),
    (
        "§2 main table oracle yes -> no",
        "| **+ metadata filter (ticker / year / doc_type)** | **60.94** | 43.34 | **yes** |",
        "| **+ metadata filter (ticker / year / doc_type)** | **60.94** | 43.34 | no |",
    ),
    (
        "§2 main table source file changed",
        "| TF-IDF — paper | 32.82 | 23.88 | no | `paper_reference.json` |",
        "| TF-IDF — paper | 32.82 | 23.88 | no | `paper_ref.json` |",
    ),
    (
        "§3.2 table R@10 38.32 -> 38.35 (duplicate value, non-main table)",
        "| bge-m3 @1024 | 38.32 | 26.40 |",
        "| bge-m3 @1024 | 38.35 | 26.40 |",
    ),
    (
        "§3.4 table R@10 60.94 -> 60.95 (duplicate value, non-main table)",
        "| **Hybrid RRF** | **60.94** | `metadata_filtered.hybrid` |",
        "| **Hybrid RRF** | **60.95** | `metadata_filtered.hybrid` |",
    ),
    (
        "§3.7 table R@10 70.33 -> 70.39 (duplicate value, non-main table)",
        "| **Qwen3-Reranker, depth 50, α=0.75** | **70.33** | 20.79 |",
        "| **Qwen3-Reranker, depth 50, α=0.75** | **70.39** | 20.79 |",
    ),
    (
        "§3.4 prose delta +22.62pp -> +22.09pp",
        "+22.62pp over unfiltered BGE",
        "+22.09pp over unfiltered BGE",
    ),
    (
        "§3.7 prose delta +38.30pp -> +38.99pp",
        "That 70.33 is +38.30pp over unfiltered BM25",
        "That 70.33 is +38.99pp over unfiltered BM25",
    ),
    (
        "delete the headline oracle caveat",
        "**Headline numbers, read with their condition.**",
        "**Headline numbers.**",
    ),
]


def main():
    clean_checks, clean_fails = vr.check_readme(vr.README)
    if clean_fails:
        print(f"FAIL: clean README did not pass ({clean_fails} failures)")
        return 1
    print(f"OK: clean README passes ({clean_checks} README checks)")

    failed = 0
    for description, old, new in MUTATIONS:
        n = vr.README.count(old)
        if n != 1:
            print(f"FAIL: mutation target found {n} times: {description}")
            failed += 1
            continue
        mutated = vr.README.replace(old, new, 1)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _, fails = vr.check_readme(mutated)
        if fails == 0:
            print(f"FAIL: mutation was not rejected: {description}")
            failed += 1
        else:
            print(f"OK: mutation rejected ({fails} failures): {description}")

    total = len(MUTATIONS)
    print(f"\n{total - failed}/{total} mutation tests passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
