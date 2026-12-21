"""
extract.py
----------
WikiExtractor JSONL sanity checks (Step 5.1).

Validates that:
  - Files are valid JSON lines
  - ``text`` field is non-empty for most lines
  - Average article length is reasonable
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple


def iter_wiki_files(extract_dir: str | Path) -> Iterator[Path]:
    """
    Yield all wiki_* files under *extract_dir* (recursively),
    sorted for determinism.
    """
    root = Path(extract_dir)
    files = sorted(root.rglob("wiki_*"))
    yield from files


def iter_articles(extract_dir: str | Path) -> Iterator[Dict[str, Any]]:
    """
    Yield parsed JSON records from all wiki files.
    """
    for fpath in iter_wiki_files(extract_dir):
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def iter_articles_capped(
    extract_dir: str | Path,
    max_bytes: int,
) -> Iterator[Dict[str, Any]]:
    """
    Yield articles up to *max_bytes* of cumulative text.
    Useful for pilot runs on a subset of the corpus.
    """
    total = 0
    for article in iter_articles(extract_dir):
        text = article.get("text", "")
        total += len(text.encode("utf-8"))
        yield article
        if total >= max_bytes:
            return


def sanity_check(extract_dir: str | Path) -> Dict[str, Any]:
    """
    Run sanity checks on the WikiExtractor output.

    Returns a dict with:
      - total_files: number of wiki_* files
      - total_articles: count of JSON lines parsed
      - parse_errors: count of lines that failed JSON parse
      - empty_text: count of articles with empty text
      - avg_text_len: mean character length of text field
      - min_text_len / max_text_len
      - sample_titles: first 5 titles
    """
    root = Path(extract_dir)
    files = list(iter_wiki_files(root))

    total = 0
    parse_errors = 0
    empty_text = 0
    text_lengths: List[int] = []
    sample_titles: List[str] = []

    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    parse_errors += 1
                    continue

                total += 1
                text = rec.get("text", "")
                tlen = len(text)
                text_lengths.append(tlen)

                if tlen == 0:
                    empty_text += 1

                if len(sample_titles) < 5:
                    sample_titles.append(rec.get("title", ""))

    avg_len = sum(text_lengths) / max(1, len(text_lengths))
    min_len = min(text_lengths) if text_lengths else 0
    max_len = max(text_lengths) if text_lengths else 0

    return {
        "total_files": len(files),
        "total_articles": total,
        "parse_errors": parse_errors,
        "empty_text": empty_text,
        "avg_text_len": round(avg_len, 1),
        "min_text_len": min_len,
        "max_text_len": max_len,
        "sample_titles": sample_titles,
    }
