"""
induce.py
---------
Template induction pipeline (Step 5.6).

From the anchor index, discover language templates:
  1. For top-N anchors (by cluster size), sample M spans
  2. Align + induce LGG-style templates (multi-sequence)
  3. Accept if: coverage ≥ 3, compression_gain > 0, non-trivial (≥ 1 literal)
  4. Holdout check: template matches ≥ 1 span not in its induction set
  5. Deduplicate templates by rendered string
  6. Write templates/templates.jsonl
"""
from __future__ import annotations

import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..hdc.anchors import AnchorIndex
from ..lang.corpus import tokenize
from ..lang.templates import (
    LangTemplate, Slot, induce_template_multi, count_matches,
)
from ..lang.template_library import TemplateLibrary, TemplateRecord
from .ingest import iter_spans


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_TOP_N_ANCHORS = 1000     # top anchors to consider (up from 100)
DEFAULT_SAMPLE_M = 10            # spans sampled per anchor
DEFAULT_MIN_COVERAGE = 3         # minimum matches to accept (down from 5)
DEFAULT_MIN_LITERALS = 1         # template must have ≥ N literal tokens
DEFAULT_MIN_COMPRESSION = 0.0    # compression_gain > this


# ---------------------------------------------------------------------------
# Inverted index helper
# ---------------------------------------------------------------------------

def _build_inv(token_sets: List[set]) -> Dict[str, set]:
    """Build inverted index: lowered_token -> set of span indices.

    Uses defaultdict for faster construction vs manual key checks.
    """
    inv: Dict[str, set] = defaultdict(set)
    for idx_s, s in enumerate(token_sets):
        for tok in s:
            inv[tok].add(idx_s)
    return dict(inv)  # convert back so callers see a plain dict


# ---------------------------------------------------------------------------
# Core induction
# ---------------------------------------------------------------------------

def _spans_for_anchor(
    idx: AnchorIndex,
    anchor_i: int,
    span_dict: Dict[str, Dict],
) -> List[Dict]:
    """Return span dicts for an anchor's payload IDs."""
    pids = idx.get_anchor_payloads(anchor_i)
    return [span_dict[pid] for pid in pids if pid in span_dict]


def induce_from_anchor(
    spans: List[Dict],
    *,
    sample_m: int = DEFAULT_SAMPLE_M,
    seed: int = 42,
    n_trials: int = 3,
) -> Optional[LangTemplate]:
    """
    Given spans belonging to one anchor cluster, induce a template.

    Tries *n_trials* different random sub-samples and returns the
    best template (most literals).  Returns None if everything is
    trivial (all slots, <MIN_LITERALS literals).
    """
    rng = random.Random(seed)
    if len(spans) < 2:
        return None

    best: Optional[LangTemplate] = None

    for trial in range(n_trials):
        trial_rng = random.Random(seed + trial * 1000)
        if len(spans) > sample_m:
            chosen = trial_rng.sample(spans, sample_m)
        else:
            chosen = spans

        # Tokenize
        token_seqs = [tokenize(sp["text"]) for sp in chosen]
        # Filter to similar-length sequences (within 2x of median)
        lengths = sorted(len(s) for s in token_seqs)
        median_len = lengths[len(lengths) // 2] if lengths else 0
        if median_len > 0:
            token_seqs = [s for s in token_seqs
                          if median_len * 0.5 <= len(s) <= median_len * 2.0]

        if len(token_seqs) < 2:
            continue

        tpl = induce_template_multi(token_seqs)

        # Triviality check
        if tpl.num_literals < DEFAULT_MIN_LITERALS:
            continue
        if tpl.length == 0:
            continue
        if tpl.num_slots >= tpl.length and tpl.num_literals == 0:
            continue

        # Keep the template with the most literals
        if best is None or tpl.num_literals > best.num_literals:
            best = tpl

    return best


# ---------------------------------------------------------------------------
# N-gram pattern mining fallback
# ---------------------------------------------------------------------------

def _common_ngrams(
    token_seqs: List[List[str]],
    *,
    min_n: int = 2,
    max_n: int = 4,
    min_freq_frac: float = 0.5,
    idf_weights: Optional[Dict[str, float]] = None,
) -> List[Tuple[Tuple[str, ...], int, float]]:
    """
    Find n-gram patterns shared by at least *min_freq_frac* of sequences.

    When *idf_weights* is provided, candidate n-grams are scored by
    ``shared_fraction × avg_idf``, which demotes stop-word-heavy
    patterns (e.g. "is a") and promotes content-rich ones.

    Returns unique n-grams sorted by (score desc | length desc, freq desc).
    Each item is (ngram_tuple, support_count, avg_idf).
    """
    n_seqs = len(token_seqs)
    if n_seqs < 2:
        return []
    min_count = max(2, int(n_seqs * min_freq_frac))

    # Count n-gram occurrences across sequences (set per sequence)
    ngram_counts: Counter = Counter()
    for seq in token_seqs:
        seen: set = set()
        for n in range(min_n, max_n + 1):
            for i in range(len(seq) - n + 1):
                ng = tuple(t.lower() for t in seq[i:i + n])
                if ng not in seen:
                    ngram_counts[ng] += 1
                    seen.add(ng)

    # Filter by frequency
    common = [(ng, c) for ng, c in ngram_counts.items() if c >= min_count]

    result = []
    for ng, c in common:
        if idf_weights:
            avg_idf = sum(idf_weights.get(t, 1.0) for t in ng) / len(ng)
            score = (c / n_seqs) * avg_idf
        else:
            avg_idf = 1.0
            score = c / n_seqs
        result.append((ng, c, avg_idf, score))

    if idf_weights:
        # Score: shared_fraction × avg_idf — demotes low-IDF stop-word n-grams
        result.sort(key=lambda x: -x[3])
    else:
        # Default: longer first, then by count desc
        result.sort(key=lambda x: (-len(x[0]), -x[1]))

    return [(r[0], r[1], r[2]) for r in result]


def _ngram_to_template(ngram: Tuple[str, ...]) -> LangTemplate:
    """Convert a common n-gram pattern to a template: {X} <ngram...> {Y}."""
    elements: list = [Slot("{X}")]
    elements.extend(list(ngram))
    elements.append(Slot("{Y}"))
    slot_names = ("{X}", "{Y}")
    return LangTemplate(
        elements=tuple(elements),
        slot_names=slot_names,
        provenance={"source": "ngram_mining"},
        stats={},
    )


# ---------------------------------------------------------------------------
# Anchor pre-filter  (skip clusters unlikely to yield templates)
# ---------------------------------------------------------------------------

_SENT_SPLIT_RE = re.compile(r'(?<=[.!?])\s+')


def _split_to_sentences(text: str, min_len: int = 10) -> List[str]:
    """Split text into rough sentences by terminal punctuation."""
    parts = _SENT_SPLIT_RE.split(text.strip())
    return [s.strip() for s in parts if len(s.strip()) >= min_len]


def _anchor_is_template_friendly(
    spans: List[Dict],
    *,
    min_size: int = 10,
    max_distinct_ratio: float = 0.95,
    quick_ngram_n: int = 3,
    quick_ngram_frac: float = 0.10,
    quick_bigram_frac: float = 0.15,
    sample: int = 30,
) -> bool:
    """
    Quick heuristic check whether an anchor's spans are likely to yield
    useful templates.

    Checks:
      1. Cluster must have ≥ *min_size* spans.
      2. Token diversity ratio ``unique / total`` must be below
         *max_distinct_ratio* (filters syntactically diverse clusters).
      3. At least one 3-gram shared by ≥ 10% of spans, OR
         one 2-gram shared by ≥ 15% of spans.

    Returns True if the anchor seems worth mining.
    """
    if len(spans) < min_size:
        return False

    check = spans[:sample]
    token_seqs = [tokenize(sp["text"]) for sp in check]

    all_tokens = [t.lower() for seq in token_seqs for t in seq]
    if not all_tokens:
        return False
    distinct_ratio = len(set(all_tokens)) / len(all_tokens)
    if distinct_ratio > max_distinct_ratio:
        return False

    # Quick n-gram repetition check
    n_seqs = len(token_seqs)
    min_count_3 = max(2, int(n_seqs * quick_ngram_frac))
    min_count_2 = max(2, int(n_seqs * quick_bigram_frac))
    
    counts_3: Counter = Counter()
    counts_2: Counter = Counter()
    for seq in token_seqs:
        seen_3: set = set()
        seen_2: set = set()
        for i in range(len(seq) - 2 + 1):
            ng2 = tuple(t.lower() for t in seq[i:i + 2])
            if ng2 not in seen_2:
                counts_2[ng2] += 1
                seen_2.add(ng2)
            if i < len(seq) - 3 + 1:
                ng3 = tuple(t.lower() for t in seq[i:i + 3])
                if ng3 not in seen_3:
                    counts_3[ng3] += 1
                    seen_3.add(ng3)

    return any(c >= min_count_3 for c in counts_3.values()) or any(c >= min_count_2 for c in counts_2.values())


# ---------------------------------------------------------------------------
# Chunk-sentence mining: discover sentence templates inside chunk clusters
# ---------------------------------------------------------------------------

def _is_quality_template(tpl: LangTemplate) -> bool:
    """
    Quality gate for template acceptance.  Rejects junk patterns that
    slip through n-gram mining — single-character abbreviation fragments,
    pure punctuation, and stop-word-only patterns.

    A template passes if:
      1. It has ≥ 2 literal tokens.
      2. At least one literal is a content word (non-stop, len > 1).
      3. No more than half the literals are single characters.
      4. Not purely punctuation / bracket noise.
    """
    from .retrieval_eval import STOP_WORDS as _STOP_WORDS

    lits = [e for e in tpl.elements if isinstance(e, str)]
    if len(lits) < 2:
        return False

    # Reject if too many single-char literals (abbreviation / punct noise)
    n_single = sum(1 for l in lits if len(l) <= 1)
    if n_single > len(lits) * 0.5:
        return False

    # Require at least one content literal (non-stop, len > 1)
    has_content = any(
        l.lower() not in _STOP_WORDS and len(l) > 1 and l.isalpha()
        for l in lits
    )
    if not has_content:
        return False

    # Reject pure punctuation / bracket patterns
    alpha_lits = [l for l in lits if l.isalpha()]
    if len(alpha_lits) == 0:
        return False

    return True


def _mine_chunk_sentences(
    index: AnchorIndex,
    span_dict: Dict[str, Dict],
    sentence_token_seqs: List[List[str]],
    *,
    top_n: int = 500,
    sample_per_anchor: int = 50,
    min_coverage: int = 3,
    ngram_min_n: int = 2,
    ngram_max_n: int = 5,
    ngram_min_freq_frac: float = 0.3,
    ngram_per_anchor: int = 5,
    max_templates: int = 200,
    idf_weights: Optional[Dict[str, float]] = None,
    seed: int = 42,
) -> List[LangTemplate]:
    """
    Mine sentence-level templates from within chunk anchor clusters.

    For each top chunk anchor:
      1. Sample up to *sample_per_anchor* chunks.
      2. Split each chunk into sentences.
      3. Mine n-gram patterns from those sentences.
      4. Validate templates against the *sentence-level* corpus.

    This captures repeated sentence patterns that occur across chunks
    in the same topic cluster (e.g. "{X} was born on {Y}").
    """
    rng = random.Random(seed)
    t0 = time.perf_counter()

    anchor_sizes = [(i, a.count) for i, a in enumerate(index._anchors)]
    anchor_sizes.sort(key=lambda x: -x[1])

    # Cap to anchors that actually have enough items
    eligible = [(ai, sz) for ai, sz in anchor_sizes if sz >= 5]
    actual_top = min(top_n, len(eligible))
    print(f"    [chunk-sent] {actual_top} eligible chunk anchors to mine")

    accepted: List[LangTemplate] = []
    seen_renders: set = set()
    n_skipped_diverse = 0
    n_skipped_quality = 0

    for rank, (ai, size) in enumerate(eligible[:actual_top]):
        if len(accepted) >= max_templates:
            print(f"    [chunk-sent] hit template cap ({max_templates}) at anchor {rank}")
            break

        if rank > 0 and rank % 100 == 0:
            print(f"    [chunk-sent]   {rank}/{actual_top} anchors, "
                  f"{len(accepted)} accepted ({time.perf_counter()-t0:.1f}s)")

        spans = _spans_for_anchor(index, ai, span_dict)
        sample = spans[:sample_per_anchor]

        # Split chunks into sentences and tokenize
        sent_seqs: List[List[str]] = []
        for sp in sample:
            for sent_text in _split_to_sentences(sp["text"]):
                toks = tokenize(sent_text)
                if len(toks) >= 3:
                    sent_seqs.append(toks)

        if len(sent_seqs) < 5:
            continue

        # Quick diversity check — skip if too heterogeneous
        all_toks = [t.lower() for seq in sent_seqs for t in seq]
        if all_toks and len(set(all_toks)) / len(all_toks) > 0.90:
            n_skipped_diverse += 1
            continue

        common = _common_ngrams(
            sent_seqs,
            min_n=ngram_min_n, max_n=ngram_max_n,
            min_freq_frac=ngram_min_freq_frac,
            idf_weights=idf_weights,
        )

        for ng, local_support, avg_idf in common[:ngram_per_anchor]:
            tpl = _ngram_to_template(ng)
            if tpl.num_literals < DEFAULT_MIN_LITERALS:
                continue

            render = tpl.render()
            if render in seen_renders:
                continue

            # Validate within the chunk anchor first
            if local_support < 10:
                continue

            # Quality gate: reject single-char noise, punctuation-only,
            # stop-word-only patterns
            if not _is_quality_template(tpl):
                n_skipped_quality += 1
                continue

            # Accept it based on local support
            tpl.stats["coverage"] = local_support
            tpl.stats["support"] = local_support
            tpl.stats["holdout_hits"] = 0
            tpl.stats["compression_gain"] = round(tpl.compression_gain(local_support), 2)
            tpl.provenance["anchor_index"] = ai
            tpl.provenance["anchor_size"] = size
            tpl.provenance["rank"] = rank
            tpl.provenance["source"] = "chunk_sentence"
            tpl.provenance["level"] = "chunk"
            tpl.provenance["provisional"] = True
            tpl.provenance["support"] = local_support

            accepted.append(tpl)
            seen_renders.add(render)

    elapsed = time.perf_counter() - t0
    print(f"    [chunk-sent] done in {elapsed:.1f}s, "
          f"{len(accepted)} accepted, {n_skipped_diverse} skipped (diverse), "
          f"{n_skipped_quality} skipped (quality)")
    return accepted


def induce_templates(
    index: AnchorIndex,
    span_dict: Dict[str, Dict],
    all_token_seqs: List[List[str]],
    *,
    top_n: int = DEFAULT_TOP_N_ANCHORS,
    sample_m: int = DEFAULT_SAMPLE_M,
    min_coverage: int = DEFAULT_MIN_COVERAGE,
    min_compression: float = DEFAULT_MIN_COMPRESSION,
    seed: int = 42,
    use_ngram_fallback: bool = True,
    ngram_min_n: int = 2,
    ngram_max_n: int = 4,
    ngram_min_freq_frac: float = 0.5,
    ngram_per_anchor: int = 3,
    idf_weights: Optional[Dict[str, float]] = None,
    pre_filter: bool = True,
    train_sets_prebuilt: Optional[List[set]] = None,
    train_inv_prebuilt: Optional[Dict[str, set]] = None,
    holdout_sets_prebuilt: Optional[List[set]] = None,
    holdout_inv_prebuilt: Optional[Dict[str, set]] = None,
) -> List[LangTemplate]:
    """
    Induce templates from top-N anchors by cluster size.

    Two passes:
      1. LGG induction from each anchor's sampled spans.
      2. N-gram mining fallback (IDF-weighted when available).
    Anchors are pre-filtered by a quick diversity/repetition heuristic
    to skip clusters that are clearly too heterogeneous for templates.
    Templates are deduplicated by rendered string.

    Parameters
    ----------
    index : AnchorIndex
    span_dict : span_id → span dict
    all_token_seqs : list of tokenised spans (for coverage counting)
    top_n : how many anchors to mine
    sample_m : spans sampled per anchor
    min_coverage : minimum match count to accept
    min_compression : minimum compression_gain to accept
    use_ngram_fallback : mine common n-grams as fallback templates
    ngram_min_n : smallest n-gram to mine (default 2)
    ngram_max_n : largest n-gram to mine (default 4)
    ngram_min_freq_frac : min fraction of sequences sharing an n-gram (default 0.5)
    ngram_per_anchor : max n-gram templates per anchor (default 3)
    idf_weights : optional IDF dict for IDF-weighted n-gram ranking
    pre_filter : skip anchors that fail template-friendliness check

    Returns list of accepted LangTemplates.
    """
    rng = random.Random(seed)
    # Rank anchors by cluster size
    anchor_sizes = [(i, a.count) for i, a in enumerate(index._anchors)]
    anchor_sizes.sort(key=lambda x: -x[1])

    accepted: List[LangTemplate] = []
    seen_renders: set = set()       # dedup by rendered string
    holdout_size = max(1, len(all_token_seqs) // 10)
    holdout_seqs = all_token_seqs[-holdout_size:]
    train_seqs = all_token_seqs[:-holdout_size]
    n_skipped_filter = 0

    # --- Pre-compute token sets + inverted index (one-time cost) ---
    # Accept caller-provided indices to avoid rebuilding per level.
    if train_sets_prebuilt is not None and train_inv_prebuilt is not None:
        train_sets = train_sets_prebuilt
        train_inv = train_inv_prebuilt
        # Slice holdout from end of caller's full corpus
        holdout_sets = holdout_sets_prebuilt if holdout_sets_prebuilt is not None else [
            {t.lower() for t in seq} for seq in holdout_seqs
        ]
        holdout_inv = holdout_inv_prebuilt if holdout_inv_prebuilt is not None else _build_inv(holdout_sets)
        print(f"    [induce] using pre-built inverted index "
              f"(train={len(train_seqs)}, holdout={len(holdout_seqs)})")
    else:
        t_idx = time.perf_counter()
        print(f"    [induce] building inverted index over {len(train_seqs)} train seqs ...")
        train_sets = [{t.lower() for t in seq} for seq in train_seqs]
        holdout_sets = [{t.lower() for t in seq} for seq in holdout_seqs]
        train_inv = _build_inv(train_sets)
        holdout_inv = _build_inv(holdout_sets)
        print(f"    [induce] index built in {time.perf_counter()-t_idx:.1f}s")
    # ---

    # Import once outside hot loop
    from .retrieval_eval import STOP_WORDS as _STOP_WORDS
    _verb_list = {"is", "was", "are", "were", "has", "have",
                  "born", "died", "founded", "created"}

    salvage_candidates: List[Tuple[float, LangTemplate]] = []

    def _try_accept(tpl: LangTemplate, ai: int, size: int, rank: int,
                    source: str = "lgg", local_support: int = 0, avg_idf: float = 0.0) -> bool:
        """Score and accept a template if it passes all checks."""
        render = tpl.render()
        if render in seen_renders:
            return False

        # --- Quality gate (shared with chunk-sentence mining) ---
        if not _is_quality_template(tpl):
            return False

        # --- Cheap structural filters (no corpus scan) ---
        if tpl.num_slots > 6 or tpl.length > 12:
            return False
        if tpl.num_literals / tpl.length < 0.25:
            return False

        # For n-grams, we can use local_support and avg_idf to bypass global coverage
        # if it's a strong local pattern.
        is_strong_ngram = False
        if source == "ngram" and local_support >= 5:
            # Track A: Content frames (high IDF)
            if avg_idf >= 2.0:
                is_strong_ngram = True
            # Track B: Verb frames (lower IDF, but contains verb)
            elif avg_idf >= 1.2 and tpl.num_literals >= 3:
                has_verb = False
                for e in tpl.elements:
                    if isinstance(e, str):
                        el = e.lower()
                        if el in _verb_list or el.endswith("ed"):
                            has_verb = True
                            break
                if has_verb:
                    is_strong_ngram = True

        # Coverage on training set — use early termination with min_count
        coverage = count_matches(
            tpl, train_seqs, train_sets, train_inv,
            min_count=min_coverage if not is_strong_ngram else 0,
            max_scan=50_000,
        )

        def _salvage():
            score = local_support * avg_idf * tpl.num_literals
            if score > 0:
                tpl.stats["coverage"] = max(coverage, local_support)
                tpl.stats["support"] = local_support
                tpl.stats["holdout_hits"] = 0
                tpl.stats["compression_gain"] = round(tpl.compression_gain(max(coverage, local_support)), 2)
                tpl.provenance["anchor_index"] = ai
                tpl.provenance["anchor_size"] = size
                tpl.provenance["rank"] = rank
                tpl.provenance["source"] = source
                tpl.provenance["provisional"] = True
                tpl.provenance["support"] = local_support
                salvage_candidates.append((score, tpl))

        if coverage < min_coverage and not is_strong_ngram:
            _salvage()
            return False

        # Compression gain
        gain = tpl.compression_gain(max(coverage, local_support))
        if gain <= min_compression and not is_strong_ngram:
            _salvage()
            return False

        # Holdout check: must match at least 1 holdout span (early-terminate at 1)
        holdout_hits = count_matches(
            tpl, holdout_seqs, holdout_sets, holdout_inv,
            min_count=1,
        )
        if holdout_hits < 1 and not is_strong_ngram:
            _salvage()
            return False

        tpl.stats["coverage"] = max(coverage, local_support)
        tpl.stats["support"] = local_support
        tpl.stats["holdout_hits"] = holdout_hits
        tpl.stats["compression_gain"] = round(gain, 2)
        tpl.provenance["anchor_index"] = ai
        tpl.provenance["anchor_size"] = size
        tpl.provenance["rank"] = rank
        tpl.provenance["source"] = source
        tpl.provenance["provisional"] = False
        tpl.provenance["support"] = local_support

        accepted.append(tpl)
        seen_renders.add(render)
        return True

    # Pass 1: LGG induction (only on template-friendly anchors)
    ngram_fallback_anchors: List[Tuple[int, int, int, List[Dict]]] = []
    t_pass1 = time.perf_counter()
    n_lgg_tried = 0

    for rank, (ai, size) in enumerate(anchor_sizes[:top_n]):
        if size < 3:
            continue

        spans = _spans_for_anchor(index, ai, span_dict)

        # Pre-filter: only run LGG when anchor passes template-friendliness
        is_friendly = False
        if pre_filter and size >= 10:
            if _anchor_is_template_friendly(spans, sample=sample_m * 3):
                is_friendly = True
            else:
                n_skipped_filter += 1
        elif not pre_filter:
            # Pre-filter disabled — try everything
            is_friendly = True

        if is_friendly:
            n_lgg_tried += 1
            if n_lgg_tried % 50 == 0:
                print(f"    [induce]   LGG pass: {n_lgg_tried} tried, {rank}/{min(top_n, len(anchor_sizes))} anchors, "
                      f"{len(accepted)} accepted so far ({time.perf_counter()-t_pass1:.1f}s)")
            tpl = induce_from_anchor(spans, sample_m=sample_m, seed=seed + rank)
            if tpl is not None:
                _try_accept(tpl, ai, size, rank, source="lgg")
                
        # Always try n-gram mining too (for chunks, LGG rarely works)
        if use_ngram_fallback and len(spans) >= 3:
            ngram_fallback_anchors.append((ai, size, rank, spans))

    print(f"    [induce]   LGG pass done in {time.perf_counter()-t_pass1:.1f}s, "
          f"{n_lgg_tried} tried ({n_skipped_filter} skipped by pre-filter), "
          f"{len(accepted)} accepted")

    # Pass 2: N-gram mining (IDF-weighted when available)
    if use_ngram_fallback:
        t_pass2 = time.perf_counter()
        n_ngram_tried = 0
        for pi, (ai, size, rank, spans) in enumerate(ngram_fallback_anchors):
            if pi > 0 and pi % 100 == 0:
                print(f"    [induce]   n-gram pass: {pi}/{len(ngram_fallback_anchors)} anchors, "
                      f"{len(accepted)} accepted ({time.perf_counter()-t_pass2:.1f}s)")
            token_seqs = [tokenize(sp["text"]) for sp in spans[:sample_m]]
            common = _common_ngrams(
                token_seqs,
                min_n=ngram_min_n, max_n=ngram_max_n,
                min_freq_frac=ngram_min_freq_frac,
                idf_weights=idf_weights,
            )
            for ng, local_support, avg_idf in common[:ngram_per_anchor]:
                tpl = _ngram_to_template(ng)
                if tpl.num_literals >= DEFAULT_MIN_LITERALS:
                    n_ngram_tried += 1
                    _try_accept(tpl, ai, size, rank, source="ngram",
                                local_support=local_support, avg_idf=avg_idf)
        print(f"    [induce]   n-gram pass done in {time.perf_counter()-t_pass2:.1f}s, "
              f"{n_ngram_tried} tried, {len(accepted)} accepted")

    # Salvage top 50 provisional templates if they didn't pass hard rules
    salvage_candidates.sort(key=lambda x: -x[0])
    salvaged_count = 0
    for score, tpl in salvage_candidates:
        if salvaged_count >= 50:
            break
        render = tpl.render()
        if render not in seen_renders and _is_quality_template(tpl):
            accepted.append(tpl)
            seen_renders.add(render)
            salvaged_count += 1

    return accepted


# ---------------------------------------------------------------------------
# Save / Load templates
# ---------------------------------------------------------------------------

def _template_to_dict(tpl: LangTemplate) -> Dict[str, Any]:
    """Serialise a LangTemplate to dict."""
    elements_ser = []
    for e in tpl.elements:
        if isinstance(e, Slot):
            elements_ser.append({"slot": e.name})
        else:
            elements_ser.append({"lit": e})

    return {
        "elements": elements_ser,
        "slot_names": list(tpl.slot_names),
        "render": tpl.render(),
        "num_slots": tpl.num_slots,
        "num_literals": tpl.num_literals,
        "stats": tpl.stats,
        "provenance": tpl.provenance,
    }


def _dict_to_template(d: Dict) -> LangTemplate:
    """Deserialise a dict to LangTemplate."""
    elements = []
    for e in d["elements"]:
        if "slot" in e:
            elements.append(Slot(e["slot"]))
        else:
            elements.append(e["lit"])
    return LangTemplate(
        elements=tuple(elements),
        slot_names=tuple(d["slot_names"]),
        provenance=d.get("provenance", {}),
        stats=d.get("stats", {}),
    )


def save_templates(
    templates: List[LangTemplate],
    output_dir: str | Path,
) -> Dict[str, Any]:
    """
    Write templates/templates.jsonl + template_stats.json.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "templates.jsonl", "w", encoding="utf-8") as f:
        for tpl in templates:
            f.write(json.dumps(_template_to_dict(tpl)) + "\n")

    stats = {
        "total_templates": len(templates),
        "mean_literals": round(
            sum(t.num_literals for t in templates) / max(1, len(templates)), 2
        ),
        "mean_slots": round(
            sum(t.num_slots for t in templates) / max(1, len(templates)), 2
        ),
        "total_coverage": sum(t.stats.get("coverage", 0) for t in templates),
        "mean_compression_gain": round(
            sum(t.stats.get("compression_gain", 0) for t in templates) / max(1, len(templates)),
            2,
        ),
    }
    with open(out / "template_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    return stats


def load_templates(
    template_dir: str | Path,
) -> List[LangTemplate]:
    """Load templates from templates.jsonl."""
    p = Path(template_dir) / "templates.jsonl"
    templates: List[LangTemplate] = []
    if not p.exists():
        return templates
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                templates.append(_dict_to_template(json.loads(line)))
    return templates


# ---------------------------------------------------------------------------
# Pipeline stage
# ---------------------------------------------------------------------------

def run_induction(
    indexes: Dict[str, AnchorIndex],
    spans_path: str | Path,
    output_dir: str | Path,
    *,
    top_n: int = DEFAULT_TOP_N_ANCHORS,
    sample_m: int = DEFAULT_SAMPLE_M,
    min_coverage: int = DEFAULT_MIN_COVERAGE,
    seed: int = 42,
    idf_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Run full induction pipeline.

    Mines templates from both sentence and chunk level anchors,
    with deduplication across levels.  Additionally mines
    sentence-level templates from inside chunk anchor clusters.
    """
    t0 = time.perf_counter()
    print("  [induce] loading spans ...")
    spans = list(iter_spans(spans_path))
    span_dict = {sp["span_id"]: sp for sp in spans}

    all_templates: List[LangTemplate] = []
    sentence_token_seqs: Optional[List[List[str]]] = None

    # Level-specific n-gram config: chunks are longer so use wider
    # n-grams, lower shared fraction, more templates per anchor.
    _level_ngram_cfg = {
        "sentence": dict(ngram_min_n=2, ngram_max_n=4, ngram_min_freq_frac=0.5,
                         ngram_per_anchor=3),
        "chunk":    dict(ngram_min_n=3, ngram_max_n=6, ngram_min_freq_frac=0.35,
                         ngram_per_anchor=5),
    }

    for level in ("sentence", "chunk"):
        level_spans = [sp for sp in spans if sp["level"] == level]
        # Use pre-tokenized span data instead of re-tokenizing
        all_token_seqs = [sp["tokens"] if isinstance(sp.get("tokens"), list)
                          else list(sp.get("tokens", tokenize(sp["text"])))
                          for sp in level_spans]
        print(f"  [induce] {len(level_spans)} {level} spans ready")

        # Keep sentence token seqs for chunk-sentence mining later
        if level == "sentence":
            sentence_token_seqs = all_token_seqs

        level_index = indexes.get(level)
        if level_index is None:
            print(f"  [induce] no {level} index — skipping")
            continue

        # Scale top_n to available anchors
        actual_top = min(top_n, level_index.num_anchors)
        print(f"  [induce] mining top {actual_top} {level} anchors ...")

        # Build inverted index once per level (not inside induce_templates)
        holdout_size = max(1, len(all_token_seqs) // 10)
        train_seqs_lev = all_token_seqs[:-holdout_size]
        holdout_seqs_lev = all_token_seqs[-holdout_size:]

        t_idx = time.perf_counter()
        print(f"  [induce] building {level} inverted index "
              f"(train={len(train_seqs_lev)}, holdout={len(holdout_seqs_lev)}) ...")
        train_sets_lev = [{t.lower() for t in seq} for seq in train_seqs_lev]
        holdout_sets_lev = [{t.lower() for t in seq} for seq in holdout_seqs_lev]
        train_inv_lev = _build_inv(train_sets_lev)
        holdout_inv_lev = _build_inv(holdout_sets_lev)
        print(f"  [induce] index built in {time.perf_counter()-t_idx:.1f}s")

        ng_cfg = _level_ngram_cfg.get(level, {})
        templates = induce_templates(
            level_index, span_dict, all_token_seqs,
            top_n=actual_top, sample_m=sample_m,
            min_coverage=min_coverage, seed=seed,
            idf_weights=idf_weights,
            train_sets_prebuilt=train_sets_lev,
            train_inv_prebuilt=train_inv_lev,
            holdout_sets_prebuilt=holdout_sets_lev,
            holdout_inv_prebuilt=holdout_inv_lev,
            **ng_cfg,
        )
        for tpl in templates:
            tpl.provenance["level"] = level
        all_templates.extend(templates)
        print(f"  [induce] {len(templates)} {level} templates accepted")

    # Chunk-sentence mining: discover sentence patterns inside chunk clusters
    chunk_index = indexes.get("chunk")
    if chunk_index and sentence_token_seqs:
        print(f"  [induce] mining sentence patterns inside chunk clusters ...")
        chunk_sent_templates = _mine_chunk_sentences(
            chunk_index, span_dict, sentence_token_seqs,
            idf_weights=idf_weights, seed=seed,
        )
        all_templates.extend(chunk_sent_templates)
        print(f"  [induce] {len(chunk_sent_templates)} chunk-sentence "
              f"templates accepted")

    # Final cross-level dedup by rendered string
    seen: set = set()
    deduped: List[LangTemplate] = []
    for tpl in all_templates:
        r = tpl.render()
        if r not in seen:
            deduped.append(tpl)
            seen.add(r)

    elapsed = time.perf_counter() - t0
    print(f"  [induce] {len(deduped)} templates total "
          f"({len(all_templates) - len(deduped)} deduped) in {elapsed:.1f}s")

    stats = save_templates(deduped, output_dir)
    stats["elapsed_s"] = round(elapsed, 1)
    return stats
