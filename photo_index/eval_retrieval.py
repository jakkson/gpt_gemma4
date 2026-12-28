#!/usr/bin/env python3
"""Tiny retrieval regression suite — the scoreboard for search quality.

Each case is a query plus what a correct top-K result set must contain. Runs
locally in seconds, no Claude tokens. Seed it with every query that has broken
in the wild so a fix that helps one query can't silently regress another.

The cases are real personal queries, so they live in a gitignored local file,
``data/eval_cases.json`` (override with PHOTO_INDEX_EVAL_CASES), never in the
public repo. Format — a JSON list of:

  {"query": "...", "expect": {...}, "why": "optional note"}

where ``expect`` holds one of:
  "text":        substring that must appear in some top-K row's filename/ocr_text
  "uuid_prefix": a uuid prefix that must appear among top-K rows
  "no_future":   substring that no top-3 row dated today-or-later may contain
                 (a "next X" with nothing scheduled must not invent one)
  "absent":      substring that must not appear in any top-3 row
plus optional "self_correct_only": true to run a case only with --corrected.

Usage:
  python -m photo_index.eval_retrieval                 # base retrieval
  python -m photo_index.eval_retrieval --corrected     # with self-correction
                                                        # (needs LM Studio)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

os.environ.setdefault("PHOTO_INDEX_LLM_BACKEND", "openai")
os.environ.setdefault("PHOTO_INDEX_LLM_BASE_URL", "http://127.0.0.1:1234/v1")

_ROOT = Path(__file__).resolve().parent.parent
_DB = _ROOT / "data" / "photo_index.sqlite"
_CASES = Path(os.environ.get("PHOTO_INDEX_EVAL_CASES", _ROOT / "data" / "eval_cases.json"))
_MODEL = os.environ.get("PHOTO_INDEX_QA_MODEL", "qwen3-30b-a3b-instruct-2507")

_EXPECT_KEYS = ("text", "uuid_prefix", "no_future", "absent")


def load_cases(path: Path = _CASES) -> list[tuple[str, dict]]:
    if not path.is_file():
        sys.exit(f"No eval cases at {path}. Create it (format in this module's "
                 f"docstring) or copy it from the machine that has it.")
    cases = []
    for i, c in enumerate(json.loads(path.read_text())):
        expect = c.get("expect") or {}
        if not c.get("query") or not any(k in expect for k in _EXPECT_KEYS):
            sys.exit(f"{path}: case #{i + 1} needs a query and one of {_EXPECT_KEYS}")
        cases.append((c["query"], expect))
    return cases


def _row_blob(r) -> str:
    return f"{r['filename'] or ''} {r['ocr_text'] or ''}".lower()


def _passes(rows, expect) -> bool:
    if "uuid_prefix" in expect:
        return any(str(r["uuid"]).startswith(expect["uuid_prefix"]) for r in rows)
    if "no_future" in expect:
        needle = expect["no_future"].lower()
        today = date.today().isoformat()
        return not any(
            needle in _row_blob(r) and str(r["date_iso"] or "")[:10] >= today
            for r in rows[:3]
        )
    if "absent" in expect:
        needle = expect["absent"].lower()
        return not any(needle in _row_blob(r) for r in rows[:3])
    needle = expect["text"].lower()
    return any(needle in _row_blob(r) for r in rows)


def _want_label(expect: dict) -> str:
    for k in _EXPECT_KEYS:
        if k in expect:
            return expect[k] if k in ("text", "uuid_prefix") else f"{k}:{expect[k]}"
    return "?"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corrected", action="store_true",
                    help="run the self-correcting retrieval path (needs the LLM)")
    ap.add_argument("--top-k", type=int, default=15)
    args = ap.parse_args(argv)

    cases = load_cases()
    from photo_index.gradio_app import (
        _retrieve_rows, _retrieve_rows_corrected, _wants_recent_sort,
        SORT_RECENT, SORT_RELEVANT,
    )

    passed = 0
    total = 0
    for q, expect in cases:
        if expect.get("self_correct_only") and not args.corrected:
            continue  # base retrieval genuinely can't resolve this one
        total += 1
        # Mirror the app's sort decision exactly.
        sort = SORT_RECENT if _wants_recent_sort(q) else SORT_RELEVANT
        note = None
        if args.corrected:
            rows, note = _retrieve_rows_corrected(_DB, q, args.top_k, sort, False, _MODEL)
        else:
            rows = _retrieve_rows(_DB, q, args.top_k, sort, False)
        ok = _passes(rows, expect)
        passed += ok
        tail = f"  (rewrote → {note!r})" if note else ""
        print(f"  [{'PASS' if ok else 'FAIL'}] {q[:52]:52s} want={_want_label(expect)!r}{tail}")

    print(f"\n{passed}/{total} passed"
          f"{' (self-correcting)' if args.corrected else ' (base)'}")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
