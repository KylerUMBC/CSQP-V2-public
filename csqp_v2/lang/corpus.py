"""
corpus.py
---------
Deterministic corpus ingestion for the CSQP English substrate.

Provides:
  - Deterministic document IDs via SHA-256 of normalised text
  - Multi-granularity chunking: sentence, paragraph, fixed-token windows
  - Deterministic tokenisation v0: whitespace + punctuation split
  - Span metadata: (doc_id, span_id, offset, level, raw_text, tokens)
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Deterministic tokeniser v0
# ---------------------------------------------------------------------------

# Splits on whitespace and separates punctuation as individual tokens.
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[^\s]")


def tokenize(text: str) -> List[str]:
    """
    Deterministic tokenisation: whitespace + punctuation split.

    • Keeps contractions (e.g. "don't" → ["don't"])
    • Separates punctuation from words
    • Case-preserving (normalisation happens at encoding time if desired)
    """
    return _TOKEN_RE.findall(text)


# ---------------------------------------------------------------------------
# Text normalisation (for hashing)
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """
    Normalise text for deterministic hashing:
      1. Unicode NFC normalisation
      2. Strip leading/trailing whitespace
      3. Collapse internal whitespace runs to single space
    """
    text = unicodedata.normalize("NFC", text)
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def doc_id(text: str) -> str:
    """
    Deterministic document ID: SHA-256 hex digest of normalised text.
    """
    normed = normalize_text(text)
    return hashlib.sha256(normed.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Span metadata
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Span:
    """
    A chunk of text at a specific granularity level.

    Attributes
    ----------
    doc_id : str
        SHA-256 hex of the parent document's normalised text.
    span_id : str
        Unique identifier: ``{doc_id}:{level}:{index}``.
    offset : int
        Character offset into the original document.
    level : str
        Granularity level: "sentence", "paragraph", "window".
    raw_text : str
        The original (un-normalised) text of this span.
    tokens : Tuple[str, ...]
        Tokenised form of the span.
    """
    doc_id: str
    span_id: str
    offset: int
    level: str
    raw_text: str
    tokens: Tuple[str, ...]


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

# Simple rule-based sentence splitter.  Splits on .!? followed by whitespace
# or end-of-string, respecting common abbreviations.
_SENT_RE = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z\"])|(?<=[.!?])$",
)


def split_sentences(text: str) -> List[str]:
    """
    Split text into sentences using simple regex heuristics.
    """
    parts = _SENT_RE.split(text)
    return [s.strip() for s in parts if s and s.strip()]


# ---------------------------------------------------------------------------
# Paragraph splitting
# ---------------------------------------------------------------------------

_PARA_RE = re.compile(r"\n\s*\n")


def split_paragraphs(text: str) -> List[str]:
    """
    Split text on blank-line boundaries (two+ newlines).
    """
    parts = _PARA_RE.split(text)
    return [p.strip() for p in parts if p and p.strip()]


# ---------------------------------------------------------------------------
# Fixed-token windows
# ---------------------------------------------------------------------------

def token_windows(
    tokens: List[str],
    window_size: int = 256,
    overlap: int = 64,
) -> List[List[str]]:
    """
    Produce overlapping fixed-size token windows.

    Parameters
    ----------
    tokens : list of str
    window_size : int
        Number of tokens per window (default 256).
    overlap : int
        Number of tokens shared between consecutive windows (default 64).
    """
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    step = max(1, window_size - overlap)
    windows: List[List[str]] = []
    for start in range(0, len(tokens), step):
        chunk = tokens[start : start + window_size]
        if chunk:
            windows.append(chunk)
        if start + window_size >= len(tokens):
            break
    return windows


# ---------------------------------------------------------------------------
# Document container
# ---------------------------------------------------------------------------

@dataclass
class Document:
    """
    A single ingested document with pre-computed spans at all levels.
    """
    doc_id: str
    raw_text: str
    tokens: Tuple[str, ...]
    spans: Dict[str, List[Span]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Corpus — main entry point
# ---------------------------------------------------------------------------

class Corpus:
    """
    Deterministic, reproducible corpus manager.

    Usage
    -----
    >>> corpus = Corpus()
    >>> doc = corpus.ingest("The quick brown fox. The lazy dog.")
    >>> corpus.get_spans("sentence")  # all sentence spans across docs
    """

    def __init__(
        self,
        window_size: int = 256,
        window_overlap: int = 64,
    ) -> None:
        self.window_size = window_size
        self.window_overlap = window_overlap
        self._docs: Dict[str, Document] = {}

    # --- Public API ---

    def ingest(self, text: str) -> Document:
        """
        Ingest a document and compute spans at all granularity levels.

        Idempotent: re-ingesting the same normalised text is a no-op
        (returns the existing Document).
        """
        did = doc_id(text)
        if did in self._docs:
            return self._docs[did]

        all_tokens = tuple(tokenize(text))

        doc = Document(doc_id=did, raw_text=text, tokens=all_tokens)

        # Sentence spans
        doc.spans["sentence"] = self._make_spans(
            did, text, split_sentences(text), "sentence",
        )

        # Paragraph spans
        doc.spans["paragraph"] = self._make_spans(
            did, text, split_paragraphs(text), "paragraph",
        )

        # Fixed-token window spans
        windows = token_windows(
            list(all_tokens), self.window_size, self.window_overlap,
        )
        window_spans: List[Span] = []
        for idx, win_tokens in enumerate(windows):
            raw = " ".join(win_tokens)
            window_spans.append(Span(
                doc_id=did,
                span_id=f"{did}:window:{idx}",
                offset=idx * max(1, self.window_size - self.window_overlap),
                level="window",
                raw_text=raw,
                tokens=tuple(win_tokens),
            ))
        doc.spans["window"] = window_spans

        self._docs[did] = doc
        return doc

    def get_doc(self, did: str) -> Optional[Document]:
        return self._docs.get(did)

    @property
    def documents(self) -> List[Document]:
        return list(self._docs.values())

    def get_spans(self, level: str) -> List[Span]:
        """Return all spans at a given level across all documents."""
        result: List[Span] = []
        for doc in self._docs.values():
            result.extend(doc.spans.get(level, []))
        return result

    def all_spans(self) -> List[Span]:
        """Return every span across all levels and documents."""
        result: List[Span] = []
        for doc in self._docs.values():
            for level_spans in doc.spans.values():
                result.extend(level_spans)
        return result

    def __len__(self) -> int:
        return len(self._docs)

    # --- Internal helpers ---

    @staticmethod
    def _make_spans(
        did: str,
        full_text: str,
        chunks: List[str],
        level: str,
    ) -> List[Span]:
        """
        Build Span objects for a list of text chunks, tracking character offsets.
        """
        spans: List[Span] = []
        search_start = 0
        for idx, chunk in enumerate(chunks):
            offset = full_text.find(chunk, search_start)
            if offset == -1:
                offset = search_start  # fallback
            else:
                search_start = offset + len(chunk)
            spans.append(Span(
                doc_id=did,
                span_id=f"{did}:{level}:{idx}",
                offset=offset,
                level=level,
                raw_text=chunk,
                tokens=tuple(tokenize(chunk)),
            ))
        return spans
