"""
ingest.py
---------
WikiExtractor JSONL → CSQP corpus spans (Step 5.2).

Reads WikiExtractor articles, produces ``spans.jsonl`` where each line is
a span with stable IDs, tokens, and provenance.

Span policy
-----------
  Sentence spans: 6–40 tokens (drop shorter/longer)
  Chunk spans:    256 tokens with 64 overlap
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from ..lang.corpus import tokenize, split_sentences, token_windows, normalize_text


# ---------------------------------------------------------------------------
# Stable ID generation
# ---------------------------------------------------------------------------

def _stable_doc_id(article_id: str, title: str, url: str = "") -> str:
    """Deterministic doc_id from article metadata."""
    key = f"{article_id}|{title}|{url}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _stable_span_id(doc_id: str, level: str, index: int) -> str:
    """Deterministic span_id."""
    return f"{doc_id}:{level}:{index}"


# ---------------------------------------------------------------------------
# Single-article span generation
# ---------------------------------------------------------------------------

def _article_to_spans(
    article: Dict[str, Any],
    source_path: str = "",
    line_no: int = 0,
    min_sent_tokens: int = 6,
    max_sent_tokens: int = 40,
    chunk_size: int = 256,
    chunk_overlap: int = 64,
) -> List[Dict[str, Any]]:
    """
    Convert one WikiExtractor article to span records.

    Returns list of dicts ready for JSONL serialisation.
    """
    text = article.get("text", "")
    if not text.strip():
        return []

    aid = str(article.get("id", ""))
    title = article.get("title", "")
    url = article.get("url", "")
    did = _stable_doc_id(aid, title, url)

    all_tokens = tokenize(text)
    spans: List[Dict[str, Any]] = []

    # --- Sentence spans ---
    sentences = split_sentences(text)
    sent_idx = 0
    for sent in sentences:
        toks = tokenize(sent)
        if len(toks) < min_sent_tokens or len(toks) > max_sent_tokens:
            continue
        sid = _stable_span_id(did, "sentence", sent_idx)
        spans.append({
            "span_id": sid,
            "doc_id": did,
            "level": "sentence",
            "text": sent,
            "tokens": toks,
            "token_count": len(toks),
            "provenance": {
                "article_id": aid,
                "title": title,
                "source_path": source_path,
                "line_no": line_no,
            },
        })
        sent_idx += 1

    # --- Chunk spans ---
    windows = token_windows(all_tokens, window_size=chunk_size, overlap=chunk_overlap)
    for cidx, win_toks in enumerate(windows):
        sid = _stable_span_id(did, "chunk", cidx)
        spans.append({
            "span_id": sid,
            "doc_id": did,
            "level": "chunk",
            "text": " ".join(win_toks),
            "tokens": win_toks,
            "token_count": len(win_toks),
            "provenance": {
                "article_id": aid,
                "title": title,
                "source_path": source_path,
                "line_no": line_no,
            },
        })

    return spans


# ---------------------------------------------------------------------------
# Batch ingestion
# ---------------------------------------------------------------------------

def ingest_articles(
    articles: Iterator[Dict[str, Any]],
    output_path: str | Path,
    *,
    min_sent_tokens: int = 6,
    max_sent_tokens: int = 40,
    chunk_size: int = 256,
    chunk_overlap: int = 64,
    progress_interval: int = 1000,
) -> Dict[str, Any]:
    """
    Ingest articles and write spans.jsonl.

    Returns stats dict.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    total_articles = 0
    total_spans = 0
    sentence_spans = 0
    chunk_spans = 0
    t0 = time.perf_counter()

    with open(out, "w", encoding="utf-8") as f:
        for article in articles:
            spans = _article_to_spans(
                article,
                min_sent_tokens=min_sent_tokens,
                max_sent_tokens=max_sent_tokens,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            for span in spans:
                # Write compact JSONL (tokens as list of strings)
                f.write(json.dumps(span, ensure_ascii=False) + "\n")
                total_spans += 1
                if span["level"] == "sentence":
                    sentence_spans += 1
                else:
                    chunk_spans += 1

            total_articles += 1
            if total_articles % progress_interval == 0:
                elapsed = time.perf_counter() - t0
                print(f"  [{total_articles} articles, {total_spans} spans, "
                      f"{elapsed:.1f}s]")

    elapsed = time.perf_counter() - t0
    stats = {
        "total_articles": total_articles,
        "total_spans": total_spans,
        "sentence_spans": sentence_spans,
        "chunk_spans": chunk_spans,
        "elapsed_s": round(elapsed, 2),
        "output_path": str(out),
    }
    return stats


# ---------------------------------------------------------------------------
# Span reader (for downstream stages)
# ---------------------------------------------------------------------------

def iter_spans(spans_path: str | Path) -> Iterator[Dict[str, Any]]:
    """Yield span dicts from a spans.jsonl file."""
    with open(spans_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_spans(
    spans_path: str | Path,
    level: Optional[str] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Load spans from JSONL, optionally filtering by level and limiting count.
    """
    result: List[Dict[str, Any]] = []
    for span in iter_spans(spans_path):
        if level is not None and span.get("level") != level:
            continue
        result.append(span)
        if limit is not None and len(result) >= limit:
            break
    return result


def span_dict_to_corpus_span(d: Dict[str, Any]) -> "Span":
    """Convert a span dict (from JSONL) to a corpus.Span object."""
    from ..lang.corpus import Span
    return Span(
        doc_id=d["doc_id"],
        span_id=d["span_id"],
        offset=0,
        level=d["level"],
        raw_text=d["text"],
        tokens=tuple(d["tokens"]),
    )
