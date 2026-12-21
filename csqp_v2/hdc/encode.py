"""
encode.py
---------
English thread encoder for CSQP's HDC substrate.

Encoding v4 (two-channel):
  Content channel (orderless, IDF-weighted):
    content = Σ_i  idf_q(w_i) · v(w_i)

  Order channel (positional / syntactic):
    order = Σ_i p(i) ⊗ v(w_i)
          + λ₂ · bigrams
          + λ₃ · trigrams
          + λ_cng · char n-grams

  Combined:
    thread = normalize(α · content + β · order)

  IDF is quantised to int (scale=16) so the content channel stays int32.
  Default weights: α=1.0, β=0.35 (content-dominant for retrieval).

Cache:
  Thread cache keyed by (span_id, encoder_version, features).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .vectors import HVec, base_vec, bind, bundle, normalize, get_dimension

# ---------------------------------------------------------------------------
# Encoder version tag (increment when encoding scheme changes)
# ---------------------------------------------------------------------------

ENCODER_VERSION: int = 4

# ---------------------------------------------------------------------------
# Role vectors (deterministic keys)
# ---------------------------------------------------------------------------

_POSITION_ROLE_PREFIX = "__pos__"
_BIGRAM_ROLE_KEY = "__role_bigram__"
_TRIGRAM_ROLE_KEY = "__role_trigram__"

# IDF hard-clipping bounds — prevents ultra-common tokens (the, is, a)
# from collapsing to zero and ultra-rare tokens from dominating.
IDF_FLOOR: float = 0.5
IDF_CAP: float = 10.0

# IDF quantisation scale — multiply clipped IDF by this before rounding
# to integer.  Keeps the content channel in int32.
IDF_QUANT_SCALE: int = 16

# Two-channel weights  (α · content + β · order)
CONTENT_WEIGHT: float = 1.0
ORDER_WEIGHT: float = 0.35

# ---------------------------------------------------------------------------
# Level-aware weight presets
# ---------------------------------------------------------------------------
# Sentences are short and word-order-rich  → emphasise order channel.
# Chunks are long, bag-of-words dominant    → emphasise content channel.
# A shared "cross-level" preset sits between the two so that sentence
# and chunk encodings project into a comparable similarity space.

LEVEL_WEIGHTS: Dict[str, Dict[str, float]] = {
    "sentence": {"content_weight": 1.0, "order_weight": 0.6,
                 "bigram_weight": 0.5, "include_trigrams": True,
                 "use_char_ngrams": True, "char_ngram_weight": 0.3},
    "chunk":    {"content_weight": 1.0, "order_weight": 0.0,
                 "bigram_weight": 0.0, "include_trigrams": False,
                 "use_char_ngrams": False, "char_ngram_weight": 0.0},
    # Cross-level preset: mid-point that both levels are projected towards
    "cross":    {"content_weight": 1.0, "order_weight": 0.15,
                 "bigram_weight": 0.15, "include_trigrams": False,
                 "use_char_ngrams": False, "char_ngram_weight": 0.0},
}


def level_encode_tokens(
    tokens: Sequence[str],
    level: str = "sentence",
    idf_weights: Optional[Dict[str, float]] = None,
    **overrides,
) -> HVec:
    """
    Encode tokens using level-aware weight presets.

    Parameters
    ----------
    tokens : sequence of str
    level : "sentence", "chunk", or "cross"
    idf_weights : optional IDF dict
    **overrides : any extra kwargs forwarded to encode_tokens
    """
    preset = LEVEL_WEIGHTS.get(level, LEVEL_WEIGHTS["sentence"]).copy()
    preset.update(overrides)
    # Convert bool-ish flags
    inc_tri = preset.pop("include_trigrams", True)
    use_cng = preset.pop("use_char_ngrams", False)
    return encode_tokens(
        tokens,
        idf_weights=idf_weights,
        include_trigrams=inc_tri,
        use_char_ngrams=use_cng,
        **preset,
    )


# ---------------------------------------------------------------------------
# Cross-level projection
# ---------------------------------------------------------------------------

def cross_level_thread(
    tokens: Sequence[str],
    source_level: str = "sentence",
    idf_weights: Optional[Dict[str, float]] = None,
    blend: float = 0.5,
) -> HVec:
    """
    Produce a thread optimised for cross-level retrieval.

    Blends the source-level encoding with the "cross" preset so that
    sentence→chunk and chunk→sentence similarity is maximised.

    Parameters
    ----------
    tokens : token sequence
    source_level : the natural level ("sentence" or "chunk")
    idf_weights : optional IDF dict
    blend : interpolation weight (0 = pure cross, 1 = pure source)
    """
    from .vectors import normalize as _norm
    src = level_encode_tokens(tokens, level=source_level,
                              idf_weights=idf_weights)
    cross = level_encode_tokens(tokens, level="cross",
                                idf_weights=idf_weights)
    combined = (blend * src.astype(np.float64)
                + (1.0 - blend) * cross.astype(np.float64))
    return _norm(combined.astype(np.int32))


def _position_vec(i: int) -> HVec:
    """Deterministic position-role vector for index *i*."""
    return base_vec(f"{_POSITION_ROLE_PREFIX}{i}")


def _bigram_role() -> HVec:
    """Deterministic role vector for bigram binding."""
    return base_vec(_BIGRAM_ROLE_KEY)


def _trigram_role() -> HVec:
    """Deterministic role vector for trigram binding."""
    return base_vec(_TRIGRAM_ROLE_KEY)


def _token_vec(token: str) -> HVec:
    """Base vector for a token (lowercased for case-insensitive matching)."""
    return base_vec(token.lower())


# ---------------------------------------------------------------------------
# Character n-gram enrichment (optional)
# ---------------------------------------------------------------------------

_NGRAM_PREFIX = "__cng__"

# Global char-ngram vector cache — persists across encode_tokens calls
_CHAR_NGRAM_CACHE: Dict[str, HVec] = {}


def _char_ngrams(token: str, n: int = 3) -> List[str]:
    """Character n-grams with boundary markers: '#cat#' -> ['#ca', 'cat', 'at#']."""
    padded = f"#{token.lower()}#"
    if len(padded) < n:
        return [padded]
    return [padded[i:i + n] for i in range(len(padded) - n + 1)]


def _char_ngram_vec(token: str) -> HVec:
    """Bundle of character 3-gram base vectors for a token."""
    ngrams = _char_ngrams(token)
    if not ngrams:
        return base_vec(token.lower())
    vecs = [base_vec(f"{_NGRAM_PREFIX}{ng}") for ng in ngrams]
    if len(vecs) == 1:
        return vecs[0]
    return bundle(vecs)


# ---------------------------------------------------------------------------
# Core encoding functions
# ---------------------------------------------------------------------------

def encode_tokens(
    tokens: Sequence[str],
    bigram_weight: float = 0.5,
    include_bigrams: bool = True,
    trigram_weight: float = 0.3,
    include_trigrams: bool = True,
    idf_weights: Optional[Dict[str, float]] = None,
    use_char_ngrams: bool = False,
    char_ngram_weight: float = 0.3,
    idf_floor: float = IDF_FLOOR,
    idf_cap: float = IDF_CAP,
    content_weight: float = CONTENT_WEIGHT,
    order_weight: float = ORDER_WEIGHT,
) -> HVec:
    """
    Encode a token sequence into a single hypervector (thread).

    Two-channel encoding (v4):

      **Content channel** (orderless, IDF-weighted):
        content = Σ_i  idf_q(w_i) · v(w_i)

      **Order channel** (positional / syntactic, no IDF):
        order = Σ_i p(i) ⊗ v(w_i)
              + λ₂ · Σ_i g2 ⊗ v(w_i) ⊗ v(w_{i+1})
              + λ₃ · Σ_i g3 ⊗ v(w_i) ⊗ v(w_{i+1}) ⊗ v(w_{i+2})
              + λ_cng · Σ_i cng(w_i)

      Combined:  thread = normalize(α · content + β · order)

    IDF is quantised to int (scale=IDF_QUANT_SCALE) so the content
    channel stays int32 throughout.  The order channel is also int32.
    Float64 is used only once at the final α/β combination.

    Parameters
    ----------
    tokens : sequence of str
        The tokens to encode.
    bigram_weight : float
        Weight λ₂ for the bigram term (default 0.5).
    include_bigrams : bool
        Whether to add the bigram term (default True).
    trigram_weight : float
        Weight λ₃ for the trigram term (default 0.3).
    include_trigrams : bool
        Whether to add the trigram term (default True).
    idf_weights : dict or None
        Token → IDF weight mapping.  Higher = rarer (more informative).
        When provided, each token contribution in the *content* channel
        is scaled by its quantised IDF.
    use_char_ngrams : bool
        Add an additive character 3-gram term to the order channel.
    char_ngram_weight : float
        Weight of the char n-gram accumulator (default 0.3).
    idf_floor : float
        Minimum IDF value — tokens below this are clamped up (default 0.5).
    idf_cap : float
        Maximum IDF value — tokens above this are clamped down (default 10.0).
    content_weight : float
        α — weight of the content channel (default 1.0).
    order_weight : float
        β — weight of the order channel (default 0.35).

    Returns
    -------
    HVec
        The encoded thread (±1 hypervector).
    """
    D = get_dimension()
    N = len(tokens)

    if N == 0:
        return np.ones(D, dtype=np.int8)

    # --- Pre-cache all per-token data once ---

    _tok_lower = [t.lower() for t in tokens]
    _tok_cache: Dict[str, HVec] = {}
    for tl in _tok_lower:
        if tl not in _tok_cache:
            _tok_cache[tl] = base_vec(tl)
    tok_vecs: List[HVec] = [_tok_cache[tl] for tl in _tok_lower]

    # Position base vectors
    pos_vecs: List[HVec] = [base_vec(f"{_POSITION_ROLE_PREFIX}{i}") for i in range(N)]

    # Quantised IDF (int) — content channel stays int32
    has_idf = idf_weights is not None
    if has_idf:
        _n = max(len(idf_weights), 1)
        _default_idf = min(max(math.log(_n + 1), idf_floor), idf_cap)
        idf_q: List[int] = [
            round(IDF_QUANT_SCALE * min(max(
                idf_weights.get(tl, _default_idf), idf_floor), idf_cap))
            for tl in _tok_lower
        ]
    else:
        # Uniform weight when IDF is disabled
        idf_q = [IDF_QUANT_SCALE] * N

    # Global char-ngram cache
    if use_char_ngrams:
        for tl in _tok_lower:
            if tl not in _CHAR_NGRAM_CACHE:
                _CHAR_NGRAM_CACHE[tl] = _char_ngram_vec(tl)

    # =================================================================
    # Content channel (orderless):  Σ idf_q[i] · v(tok_i)     [int32]
    # =================================================================
    content_acc = np.zeros(D, dtype=np.int32)
    for i in range(N):
        np.add(content_acc, idf_q[i] * tok_vecs[i].astype(np.int32),
               out=content_acc)

    # =================================================================
    # Order channel: pos-bound + bigrams + trigrams + char-ngrams [int32]
    # =================================================================
    order_acc = np.zeros(D, dtype=np.int32)

    # Unigram: Σ p(i) ⊗ v(w_i)
    for i in range(N):
        bound = (pos_vecs[i] * tok_vecs[i]).view(np.int8)
        np.add(order_acc, bound.astype(np.int32), out=order_acc)

    # Bigram: λ₂ · Σ g2 ⊗ v(w_i) ⊗ v(w_{i+1})
    if include_bigrams and N >= 2:
        g2 = base_vec(_BIGRAM_ROLE_KEY)
        bigram_acc = np.zeros(D, dtype=np.int32)
        for i in range(N - 1):
            pair = (tok_vecs[i] * tok_vecs[i + 1]).view(np.int8)
            bound = (g2 * pair).view(np.int8)
            np.add(bigram_acc, bound.astype(np.int32), out=bigram_acc)
        bw_q = round(bigram_weight * IDF_QUANT_SCALE)
        np.add(order_acc, bw_q * bigram_acc, out=order_acc)

    # Trigram: λ₃ · Σ g3 ⊗ v(w_i) ⊗ v(w_{i+1}) ⊗ v(w_{i+2})
    if include_trigrams and N >= 3:
        g3 = base_vec(_TRIGRAM_ROLE_KEY)
        trigram_acc = np.zeros(D, dtype=np.int32)
        for i in range(N - 2):
            triple = (tok_vecs[i] * tok_vecs[i + 1] * tok_vecs[i + 2]).view(np.int8)
            bound = (g3 * triple).view(np.int8)
            np.add(trigram_acc, bound.astype(np.int32), out=trigram_acc)
        tw_q = round(trigram_weight * IDF_QUANT_SCALE)
        np.add(order_acc, tw_q * trigram_acc, out=order_acc)

    # Char n-gram: λ_cng · Σ cng(w_i)
    if use_char_ngrams:
        ngram_acc = np.zeros(D, dtype=np.int32)
        for i in range(N):
            cv = _CHAR_NGRAM_CACHE[_tok_lower[i]]
            np.add(ngram_acc, cv.astype(np.int32), out=ngram_acc)
        cw_q = round(char_ngram_weight * IDF_QUANT_SCALE)
        np.add(order_acc, cw_q * ngram_acc, out=order_acc)

    # =================================================================
    # Combine:  normalize(α · content + β · order)
    # =================================================================
    combined = (content_weight * content_acc.astype(np.float64)
                + order_weight * order_acc.astype(np.float64))
    return normalize(combined.astype(np.int32))


def encode_span(span: "Span", **kwargs) -> HVec:
    """
    Encode a Span object, using its pre-tokenised form.

    Parameters
    ----------
    span : csqp.lang.corpus.Span
        A span with a ``.tokens`` attribute.

    Returns
    -------
    HVec
        The encoded thread.
    """
    return _cached_encode(span.span_id, span.tokens, **kwargs)


# ---------------------------------------------------------------------------
# Thread cache
# ---------------------------------------------------------------------------

# Key: (span_id, encoder_version) → HVec
_THREAD_CACHE: Dict[Tuple[str, int], HVec] = {}


def _cached_encode(
    span_id: str,
    tokens: Sequence[str],
    **kwargs,
) -> HVec:
    """Encode tokens with caching by (span_id, version, features)."""
    key = (
        span_id, ENCODER_VERSION,
        kwargs.get("idf_weights") is not None,
        kwargs.get("use_char_ngrams", False),
        kwargs.get("include_trigrams", True),
    )
    cached = _THREAD_CACHE.get(key)
    if cached is not None:
        return cached
    vec = encode_tokens(tokens, **kwargs)
    _THREAD_CACHE[key] = vec
    return vec


def encode_text(text: str, **kwargs) -> HVec:
    """
    Convenience: tokenise a raw string and encode.

    Uses a synthetic span_id for caching.
    """
    import hashlib
    from ..lang.corpus import tokenize
    tokens = tokenize(text)
    span_id = "__text__" + hashlib.sha256(text.encode()).hexdigest()[:16]
    return _cached_encode(span_id, tokens, **kwargs)


def clear_thread_cache() -> None:
    """Clear the thread cache and global char n-gram cache."""
    _THREAD_CACHE.clear()
    _CHAR_NGRAM_CACHE.clear()


# ---------------------------------------------------------------------------
# Batch encoding
# ---------------------------------------------------------------------------

def encode_spans(spans: Sequence["Span"], **kwargs) -> List[HVec]:
    """Encode a batch of spans, returning a list of threads."""
    return [encode_span(s, **kwargs) for s in spans]
