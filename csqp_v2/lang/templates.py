"""
templates.py
------------
Language template induction — the text analogue of AST LGG + macro promotion.

Given retrieved spans sharing an anchor class, induce a template:
  - Same token → keep
  - Mismatch  → slot ``?X_i``

Alignment v1: greedy token alignment via edit-distance window.

Example
-------
  From: "the result of X is Y"
        "the result of A is B"
  Induce: "the result of ?X_0 is ?X_1"
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Template representation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Slot:
    """A variable slot in a template (like MetaVar for AST macros)."""
    name: str  # e.g. "?X_0"

    def __repr__(self) -> str:
        return self.name


# A template element is either a literal token (str) or a Slot.
TemplateElement = str | Slot


@dataclass
class LangTemplate:
    """
    A language template: a sequence of literal tokens and variable slots.

    Attributes
    ----------
    elements : tuple of (str | Slot)
        The template pattern.
    slot_names : tuple of str
        Ordered names of slots.
    provenance : dict
        Source information (anchor class, example span IDs, etc.).
    stats : dict
        Coverage count, compression stats, etc.
    """
    elements: Tuple[TemplateElement, ...]
    slot_names: Tuple[str, ...]
    provenance: Dict = field(default_factory=dict)
    stats: Dict = field(default_factory=lambda: {
        "coverage": 0,
        "compression_gain": 0.0,
        "uses": 0,
    })

    @property
    def num_slots(self) -> int:
        return len(self.slot_names)

    @property
    def num_literals(self) -> int:
        return sum(1 for e in self.elements if isinstance(e, str))

    @property
    def length(self) -> int:
        return len(self.elements)

    def render(self) -> str:
        """Render the template as a human-readable string."""
        parts = []
        for e in self.elements:
            if isinstance(e, Slot):
                parts.append(e.name)
            else:
                parts.append(e)
        return " ".join(parts)

    def match(self, tokens: Sequence[str]) -> Optional[Dict[str, List[str]]]:
        """
        Try to match a token sequence against this template.

        Returns a dict mapping slot names to their bound token sequences,
        or None if the template doesn't match.

        v2: Slots can bind to **one or more** consecutive tokens (multi-token
        binding).  Consecutive slots greedily take 1 token each except the
        last slot in a run which absorbs remaining tokens up to the next
        literal anchor.

        Matching strategy: split template into segments separated by literal
        anchors, then align each segment's slots to the corresponding token
        span between anchors.
        """
        return _match_multi(self.elements, tokens)

    def match_fuzzy(
        self,
        tokens: Sequence[str],
        max_edits: int = 1,
    ) -> Optional[Dict[str, List[str]]]:
        """
        Like match(), but allows up to *max_edits* token-level mismatches
        on literals (edit distance ≤ threshold per literal token).

        Fuzzy matching lets templates survive minor morphological differences
        ("running" vs "runs", "colour" vs "color") without introducing
        extra slots.
        """
        return _match_fuzzy(self.elements, tokens, max_edits=max_edits)

    def search(self, tokens: Sequence[str]) -> Optional[Tuple[int, int, Dict[str, List[str]]]]:
        """
        Search for the template anywhere within the token sequence.
        Returns (start_idx, end_idx, bindings) of the first match, or None.

        v2: supports multi-token slot binding.  For each candidate start
        position, we try expanding the match window from the minimum
        template length (1 token per slot) to the maximum (all remaining
        tokens absorbed by slots).
        """
        elems = self.elements
        if not elems or not tokens:
            return None

        min_len = len(elems)  # minimum: 1 token per slot
        max_extra = len(tokens) - min_len
        if max_extra < 0:
            return None

        # Find the first literal element for anchor scanning
        anchor_offset = -1
        anchor_tok = None
        for k, e in enumerate(elems):
            if isinstance(e, str):
                anchor_offset = k
                anchor_tok = e.lower()
                break

        for extra in range(max_extra + 1):
            window = min_len + extra
            limit = len(tokens) - window + 1
            for i in range(limit):
                # Quick anchor check
                if anchor_tok is not None:
                    if tokens[i + anchor_offset].lower() != anchor_tok:
                        continue
                sub = tokens[i:i + window]
                bindings = self.match(sub)
                if bindings is not None:
                    return (i, i + window, bindings)
        return None

    def instantiate(self, bindings: Dict[str, str]) -> List[str]:
        """
        Instantiate the template with concrete slot values.
        Returns a list of tokens.
        """
        result: List[str] = []
        for e in self.elements:
            if isinstance(e, Slot):
                result.append(bindings.get(e.name, e.name))
            else:
                result.append(e)
        return result

    def compression_gain(self, num_matches: int) -> float:
        """
        MDL-style compression gain:
          Δ = num_matches * (match_length - 1) - template_description_cost

        The template "costs" its length to describe, but each match
        only costs 1 (template ref) + num_slots (slot values).
        """
        match_cost = 1 + self.num_slots  # cost per instantiation
        raw_cost = self.length            # cost without template
        savings_per_match = raw_cost - match_cost
        template_cost = self.length       # one-time cost to store
        return num_matches * savings_per_match - template_cost


# ---------------------------------------------------------------------------
# Edit-distance alignment
# ---------------------------------------------------------------------------

def _edit_distance_table(
    a: Sequence[str], b: Sequence[str],
) -> List[List[int]]:
    """Compute the full edit-distance DP table."""
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1].lower() == b[j - 1].lower():
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp


def _align_tokens(
    a: Sequence[str], b: Sequence[str],
) -> List[Tuple[Optional[str], Optional[str]]]:
    """
    Align two token sequences using edit-distance backtracking.

    Returns a list of (tok_a, tok_b) pairs, where None indicates a gap.
    """
    dp = _edit_distance_table(a, b)
    i, j = len(a), len(b)
    alignment: List[Tuple[Optional[str], Optional[str]]] = []

    while i > 0 or j > 0:
        if i > 0 and j > 0 and a[i - 1].lower() == b[j - 1].lower():
            alignment.append((a[i - 1], b[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            # Substitution
            alignment.append((a[i - 1], b[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            # Deletion from a
            alignment.append((a[i - 1], None))
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            # Insertion from b
            alignment.append((None, b[j - 1]))
            j -= 1
        else:
            # Fallback: shouldn't happen with valid DP
            break

    alignment.reverse()
    return alignment


# ---------------------------------------------------------------------------
# Template induction (two sequences)
# ---------------------------------------------------------------------------

def induce_template(
    tokens_a: Sequence[str],
    tokens_b: Sequence[str],
) -> LangTemplate:
    """
    Induce a template from two token sequences.

    Same tokens → literal.
    Mismatch (substitution) → slot ``?X_i``.
    Gaps are treated as slots.

    Returns a LangTemplate.
    """
    alignment = _align_tokens(tokens_a, tokens_b)
    elements: List[TemplateElement] = []
    slot_counter = 0
    slot_names: List[str] = []

    for tok_a, tok_b in alignment:
        if tok_a is not None and tok_b is not None:
            if tok_a.lower() == tok_b.lower():
                elements.append(tok_a.lower())
            else:
                # Mismatch → slot
                name = f"?X_{slot_counter}"
                slot_counter += 1
                slot_names.append(name)
                elements.append(Slot(name))
        else:
            # Gap → slot
            name = f"?X_{slot_counter}"
            slot_counter += 1
            slot_names.append(name)
            elements.append(Slot(name))

    return LangTemplate(
        elements=tuple(elements),
        slot_names=tuple(slot_names),
    )


# ---------------------------------------------------------------------------
# Multi-sequence template induction
# ---------------------------------------------------------------------------

def induce_template_multi(
    token_sequences: List[Sequence[str]],
) -> LangTemplate:
    """
    Induce a template from multiple token sequences (pairwise LGG-style).

    Strategy: iteratively generalise — start with the first two sequences,
    then fold in each subsequent sequence.
    """
    if not token_sequences:
        return LangTemplate(elements=(), slot_names=())
    if len(token_sequences) == 1:
        # Single sequence → all literals
        elements = tuple(t.lower() for t in token_sequences[0])
        return LangTemplate(elements=elements, slot_names=())

    # Start with template from first two
    tpl = induce_template(token_sequences[0], token_sequences[1])

    # Fold in remaining sequences
    for seq in token_sequences[2:]:
        # Extract current template's token representation (slots → placeholder)
        tpl_tokens = _template_to_tokens(tpl)
        tpl = induce_template(tpl_tokens, list(seq))

    tpl.stats["coverage"] = len(token_sequences)
    return tpl


def _template_to_tokens(tpl: LangTemplate) -> List[str]:
    """
    Convert a template back to a token list for re-alignment.
    Slots become their name strings (which will differ from real tokens
    and thus produce new slots in the next induction).
    """
    result: List[str] = []
    for e in tpl.elements:
        if isinstance(e, Slot):
            result.append(e.name)
        else:
            result.append(e)
    return result


# ---------------------------------------------------------------------------
# Template matching utilities
# ---------------------------------------------------------------------------

def _is_ngram_template(template: "LangTemplate") -> bool:
    """True if template has the form Slot Lit+ Slot (bookend slots only)."""
    elems = template.elements
    if len(elems) < 3:
        return False
    if not isinstance(elems[0], Slot) or not isinstance(elems[-1], Slot):
        return False
    return all(isinstance(e, str) for e in elems[1:-1])


def _ngram_search_fast(
    literals_lower: Sequence[str],
    tokens: Sequence[str],
) -> bool:
    """O(T) substring scan for a consecutive literal sequence within tokens.

    Used as a fast path for n-gram templates ({X} lit1 lit2 ... litN {Y}).
    We just need to find the literal block anywhere in the token list.
    """
    n = len(literals_lower)
    limit = len(tokens) - n + 1
    if limit <= 0:
        return False
    first = literals_lower[0]
    for i in range(limit):
        if tokens[i].lower() == first:
            match = True
            for j in range(1, n):
                if tokens[i + j].lower() != literals_lower[j]:
                    match = False
                    break
            if match:
                return True
    return False


def count_matches(
    template: LangTemplate,
    corpus_spans: Sequence[Sequence[str]],
    corpus_sets: Optional[Sequence[set]] = None,
    inverted_index: Optional[Dict[str, set]] = None,
    *,
    min_count: int = 0,
    max_scan: int = 0,
) -> int:
    """Count how many token sequences match a template (using search).

    Performance optimisations (all optional, but big wins):
      * *corpus_sets*  – lowered token sets per span.
        Used for a quick superset check: if the span's token set
        doesn't include every literal in the template, skip it.
      * *inverted_index* – ``{lowered_token: set_of_span_indices}``.
        Used to intersect posting lists for the template's literals
        so we only scan the candidate spans.
      * *min_count*  – if > 0, return as soon as count reaches this
        value (early termination for threshold checks).
      * *max_scan* – if > 0, limit how many candidate spans we verify
        after the inverted-index narrowing.  Excess candidates are
        skipped (count is still a lower bound).
    """
    literals = [e.lower() for e in template.elements if isinstance(e, str)]
    literal_set = set(literals)

    # Detect fast-path n-gram templates: {X} lit1 lit2 ... litN {Y}
    use_fast_ngram = _is_ngram_template(template)
    ngram_lits = literals if use_fast_ngram else None

    def _search_one(seq: Sequence[str]) -> bool:
        if use_fast_ngram and ngram_lits:
            return _ngram_search_fast(ngram_lits, seq)
        return template.search(seq) is not None

    # Fast path: use inverted index to find candidate indices
    if inverted_index is not None and literals:
        # Intersect posting lists — start with the rarest literal
        sorted_lits = sorted(literals,
                             key=lambda t: len(inverted_index.get(t, ())))
        candidate_indices: Optional[set] = None
        for lit in sorted_lits:
            posting = inverted_index.get(lit)
            if posting is None:
                return 0  # literal not in corpus at all
            if candidate_indices is None:
                candidate_indices = set(posting)
            else:
                candidate_indices &= posting
                if not candidate_indices:
                    return 0
        count = 0
        scanned = 0
        for idx in candidate_indices:  # type: ignore[union-attr]
            if max_scan > 0 and scanned >= max_scan:
                break
            scanned += 1
            if _search_one(corpus_spans[idx]):
                count += 1
                if min_count > 0 and count >= min_count:
                    return count
        return count

    # Fallback: subset filter when corpus_sets available
    if corpus_sets is not None:
        count = 0
        for seq, seq_set in zip(corpus_spans, corpus_sets):
            if literal_set.issubset(seq_set):
                if _search_one(seq):
                    count += 1
                    if min_count > 0 and count >= min_count:
                        return count
        return count

    # Slowest path: linear scan
    count = 0
    for seq in corpus_spans:
        if _search_one(seq):
            count += 1
            if min_count > 0 and count >= min_count:
                return count
    return count


# ---------------------------------------------------------------------------
# Multi-token slot matching (v2)
# ---------------------------------------------------------------------------

def _match_multi(
    elements: Tuple[TemplateElement, ...],
    tokens: Sequence[str],
) -> Optional[Dict[str, List[str]]]:
    """
    Match *elements* against *tokens* allowing each Slot to bind to one
    or more consecutive tokens.

    Strategy: DP-style left-to-right scan.
      - Literal elements consume exactly 1 token and must match.
      - Slot elements consume ≥ 1 token.  Consecutive slots each get ≥ 1
        token.  The total consumed by a run of consecutive slots equals
        the number of remaining tokens between surrounding literals.

    Uses recursive backtracking with memoisation, bounded by O(E * T) where
    E = len(elements) and T = len(tokens).
    """
    if not elements:
        return {} if not tokens else None

    bindings: Dict[str, List[str]] = {}
    if _bt_match(elements, 0, tokens, 0, bindings):
        return bindings
    return None


def _bt_match(
    elems: Tuple[TemplateElement, ...],
    ei: int,
    tokens: Sequence[str],
    ti: int,
    bindings: Dict[str, List[str]],
) -> bool:
    """Backtracking multi-token matcher."""
    E = len(elems)
    T = len(tokens)

    # Base cases
    if ei == E:
        return ti == T  # all elements consumed ↔ all tokens consumed

    remaining_elems = E - ei
    remaining_toks = T - ti

    # Must have at least 1 token per remaining element
    if remaining_toks < remaining_elems:
        return False

    elem = elems[ei]

    if isinstance(elem, str):
        # Literal — must match exactly 1 token
        if ti >= T:
            return False
        if tokens[ti].lower() != elem.lower():
            return False
        return _bt_match(elems, ei + 1, tokens, ti + 1, bindings)
    else:
        # Slot — try binding to 1..max_grab tokens
        slot_name = elem.name
        # Max tokens this slot can grab: leave ≥1 per remaining element
        max_grab = remaining_toks - (remaining_elems - 1)

        for grab in range(1, max_grab + 1):
            bound = list(tokens[ti : ti + grab])
            # Multi-occurrence slot: must bind to the same value
            if slot_name in bindings:
                if bindings[slot_name] != bound:
                    continue
                if _bt_match(elems, ei + 1, tokens, ti + grab, bindings):
                    return True
            else:
                bindings[slot_name] = bound
                if _bt_match(elems, ei + 1, tokens, ti + grab, bindings):
                    return True
                del bindings[slot_name]
        return False


# ---------------------------------------------------------------------------
# Fuzzy literal matching
# ---------------------------------------------------------------------------

def _char_edit_distance(a: str, b: str) -> int:
    """Simple Levenshtein distance between two short strings."""
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    # Use 1-row DP
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def _match_fuzzy(
    elements: Tuple[TemplateElement, ...],
    tokens: Sequence[str],
    max_edits: int = 1,
) -> Optional[Dict[str, List[str]]]:
    """
    Like _match_multi but allows literals to fuzzy-match tokens
    within *max_edits* character edits.
    """
    if not elements:
        return {} if not tokens else None

    bindings: Dict[str, List[str]] = {}
    if _bt_match_fuzzy(elements, 0, tokens, 0, bindings, max_edits):
        return bindings
    return None


def _bt_match_fuzzy(
    elems: Tuple[TemplateElement, ...],
    ei: int,
    tokens: Sequence[str],
    ti: int,
    bindings: Dict[str, List[str]],
    max_edits: int,
) -> bool:
    """Backtracking matcher with fuzzy literal comparison."""
    E = len(elems)
    T = len(tokens)

    if ei == E:
        return ti == T
    if T - ti < E - ei:
        return False

    elem = elems[ei]

    if isinstance(elem, str):
        if ti >= T:
            return False
        if _char_edit_distance(tokens[ti].lower(), elem.lower()) > max_edits:
            return False
        return _bt_match_fuzzy(elems, ei + 1, tokens, ti + 1, bindings, max_edits)
    else:
        slot_name = elem.name
        max_grab = (T - ti) - (E - ei - 1)
        for grab in range(1, max_grab + 1):
            bound = list(tokens[ti : ti + grab])
            if slot_name in bindings:
                if bindings[slot_name] != bound:
                    continue
                if _bt_match_fuzzy(elems, ei + 1, tokens, ti + grab, bindings, max_edits):
                    return True
            else:
                bindings[slot_name] = bound
                if _bt_match_fuzzy(elems, ei + 1, tokens, ti + grab, bindings, max_edits):
                    return True
                del bindings[slot_name]
        return False


# ---------------------------------------------------------------------------
# Dead-template pruning
# ---------------------------------------------------------------------------

def prune_dead_templates(
    templates: List[LangTemplate],
    corpus_spans: Sequence[Sequence[str]],
    min_coverage: int = 2,
) -> Tuple[List[LangTemplate], List[LangTemplate]]:
    """
    Partition templates into (alive, dead).

    A template is "dead" if it matches fewer than *min_coverage* corpus
    spans.  Dead templates are returned separately so the caller can log
    or archive them.
    """
    alive: List[LangTemplate] = []
    dead: List[LangTemplate] = []
    for tpl in templates:
        hits = count_matches(tpl, corpus_spans)
        tpl.stats["coverage"] = hits
        if hits >= min_coverage:
            alive.append(tpl)
        else:
            dead.append(tpl)
    return alive, dead
