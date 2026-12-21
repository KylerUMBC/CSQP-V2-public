"""
retrieval.py
------------
Cross-modal retrieval: query in any modality → retrieve similar items.

Enables "describe what you want in English → retrieve similar programs →
warm-start synthesis" as well as IO-based and program-based retrieval.

The memory stores pre-computed embeddings for each modality.  Queries
are encoded on the fly and matched via cosine similarity.

Corresponds to §3.6 of the design doc.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from .text_encoder import TextEncoder
    from .io_encoder import IOEncoder
    from ..bridge.enc_sym import EncSym

from ..tasks.bool_tasks import BOOL_TASKS


class Modality(Enum):
    TEXT = "text"
    IO = "io"
    PROGRAM = "program"


@dataclass
class MemoryEntry:
    """A single entry in the cross-modal memory."""
    task_name: str
    text_embedding: Optional[torch.Tensor] = None
    io_embedding: Optional[torch.Tensor] = None
    program_embedding: Optional[torch.Tensor] = None
    is_gold: bool = False
    # Raw data for reference
    description: Optional[str] = None
    io_pairs: Optional[List[Tuple[int, int]]] = None
    program_summary: Optional[str] = None


class CrossModalMemory:
    """In-memory store of precomputed cross-modal embeddings.

    Supports incremental addition and batch retrieval.
    """

    def __init__(self) -> None:
        self._entries: List[MemoryEntry] = []
        self._name_index: Dict[str, int] = {}

    @property
    def size(self) -> int:
        return len(self._entries)

    def add(self, entry: MemoryEntry) -> None:
        """Add or update an entry (upsert by task_name)."""
        if entry.task_name in self._name_index:
            idx = self._name_index[entry.task_name]
            self._entries[idx] = entry
        else:
            self._name_index[entry.task_name] = len(self._entries)
            self._entries.append(entry)

    def get(self, task_name: str) -> Optional[MemoryEntry]:
        idx = self._name_index.get(task_name)
        if idx is not None:
            return self._entries[idx]
        return None

    def _embedding_matrix(self, modality: Modality) -> Optional[torch.Tensor]:
        """Stack all embeddings for a given modality.

        Returns ``(N, D)`` tensor or None if no embeddings are available.
        Entries missing the requested modality get zero-vectors.
        """
        vecs: List[torch.Tensor] = []
        for entry in self._entries:
            if modality == Modality.TEXT:
                v = entry.text_embedding
            elif modality == Modality.IO:
                v = entry.io_embedding
            else:
                v = entry.program_embedding
            if v is not None:
                vecs.append(v.detach())
            else:
                # Skip entries without this modality
                if vecs:
                    vecs.append(torch.zeros_like(vecs[0]))
                else:
                    vecs.append(None)  # type: ignore[arg-type]

        # Filter None entries
        non_none = [v for v in vecs if v is not None]
        if not non_none:
            return None
        # Replace None with zeros of correct dim
        D = non_none[0].size(-1)
        final = []
        for v in vecs:
            if v is None:
                final.append(torch.zeros(D))
            else:
                final.append(v)
        return torch.stack(final)  # (N, D)

    def retrieve(
        self,
        query_vec: torch.Tensor,
        modality: Modality,
        k: int = 5,
        gold_boost: float = 0.0,
    ) -> List[Tuple[MemoryEntry, float]]:
        """Retrieve the k nearest entries by cosine similarity.

        Args:
            query_vec: ``(D,)`` query embedding.
            modality: Which modality's stored embeddings to compare against.
            k: Number of results to return.

        Returns:
            List of ``(entry, similarity)`` sorted descending by similarity.
        """
        mat = self._embedding_matrix(modality)
        if mat is None or mat.size(0) == 0:
            return []

        q = F.normalize(query_vec.unsqueeze(0), dim=-1)  # (1, D)
        m = F.normalize(mat, dim=-1)  # (N, D)
        sims = (q @ m.T).squeeze(0)  # (N,)

        if gold_boost > 0.0:
            boosts = torch.tensor(
                [gold_boost if e.is_gold else 0.0 for e in self._entries],
                dtype=sims.dtype,
            )
            sims = sims + boosts

        k = min(k, sims.size(0))
        topk = torch.topk(sims, k)
        results = []
        for idx, score in zip(topk.indices.tolist(), topk.values.tolist()):
            results.append((self._entries[idx], score))
        return results


# ---------------------------------------------------------------------------
#  High-level retrieval function
# ---------------------------------------------------------------------------

def cross_modal_retrieve(
    query,
    query_modality: Modality,
    memory: CrossModalMemory,
    text_enc: Optional["TextEncoder"] = None,
    io_enc: Optional["IOEncoder"] = None,
    prog_enc: Optional["EncSym"] = None,
    target_modality: Optional[Modality] = None,
    k: int = 5,
    aligner=None,
) -> List[Tuple[MemoryEntry, float]]:
    """Retrieve similar items from memory given a query in any modality.

    The query is encoded via the appropriate encoder, then matched
    against scores in ``target_modality`` (defaults to same as query).

    Args:
        query: Raw query data — ``str`` for text, ``List[Tuple[int,int]]``
            for IO, ``str`` (summary) for program.
        query_modality: Which modality the query is in.
        memory: The cross-modal memory to search.
        text_enc: Required if query_modality is TEXT.
        io_enc: Required if query_modality is IO.
        prog_enc: Required if query_modality is PROGRAM.
        target_modality: Modality of stored embeddings to compare against.
            Defaults to ``query_modality``.
        k: Number of results.

    Returns:
        List of ``(entry, similarity)`` sorted descending.
    """
    target = target_modality or query_modality

    # Encode the query
    if query_modality == Modality.TEXT:
        if text_enc is None:
            raise ValueError("text_enc required for TEXT queries")
        text_enc.eval()
        with torch.no_grad():
            q_vec = text_enc.encode(query)
            if aligner is not None:
                q_vec = aligner.project_text(q_vec)
    elif query_modality == Modality.IO:
        if io_enc is None:
            raise ValueError("io_enc required for IO queries")
        io_enc.eval()
        with torch.no_grad():
            q_vec = io_enc.encode(query)
            if aligner is not None:
                q_vec = aligner.project_io(q_vec)
    elif query_modality == Modality.PROGRAM:
        if prog_enc is None:
            raise ValueError("prog_enc required for PROGRAM queries")
        prog_enc.eval()
        with torch.no_grad():
            q_vec = prog_enc.encode_single(query)
            if aligner is not None:
                q_vec = aligner.project_prog(q_vec)
    else:
        raise ValueError(f"Unknown modality: {query_modality}")

    return memory.retrieve(q_vec, target, k=k)


def _infer_query_type(
    text_query: Optional[str] = None,
    io_query: Optional[List[Tuple[int, int]]] = None,
) -> Optional[str]:
    if io_query:
        ys = [int(y) for _, y in io_query]
        xs = [int(x) for x, _ in io_query]
        if ys and set(ys).issubset({0, 1}) and xs and all(0 <= x <= 15 for x in xs):
            return "bool"
        return "int"

    if text_query:
        t = text_query.lower()
        bool_tokens = (
            "boolean", "parity", "gate", "xor", "and", "or", "implies",
            "borrow", "adder", "mux", "bit",
        )
        if any(tok in t for tok in bool_tokens):
            return "bool"
        return "int"

    return None


def cross_modal_retrieve_two_stage(
    memory: CrossModalMemory,
    target_modality: Modality,
    k: int,
    coarse_k: int = 64,
    query_modality: Optional[Modality] = None,
    query=None,
    text_query: Optional[str] = None,
    io_query: Optional[List[Tuple[int, int]]] = None,
    program_query: Optional[str] = None,
    text_enc: Optional["TextEncoder"] = None,
    io_enc: Optional["IOEncoder"] = None,
    prog_enc: Optional["EncSym"] = None,
    aligner=None,
    primary_weight: float = 0.7,
    text_weight: float = 0.35,
    io_weight: float = 0.45,
    program_weight: float = 0.2,
    type_bonus: float = 0.08,
    diversity_penalty: float = 0.0,
    confidence_gating: bool = False,
    margin_low: float = 0.02,
    margin_high: float = 0.12,
    primary_gain: float = 0.20,
) -> List[Tuple[MemoryEntry, float]]:
    """Two-stage retrieval with fusion reranking and type-consistency bonus.

    Stage 1: coarse retrieve using the primary query/modality.
    Stage 2: rerank candidates by a weighted fusion score:
        primary similarity + text→target + io→target + program→target + type prior.
    """
    if query_modality is None and query is not None:
        raise ValueError("query_modality is required when query is provided")

    if query is not None:
        if query_modality == Modality.TEXT:
            text_query = query
        elif query_modality == Modality.IO:
            io_query = query
        elif query_modality == Modality.PROGRAM:
            program_query = query

    # Build primary coarse list.
    if query is not None and query_modality is not None:
        coarse_results = cross_modal_retrieve(
            query=query,
            query_modality=query_modality,
            memory=memory,
            text_enc=text_enc,
            io_enc=io_enc,
            prog_enc=prog_enc,
            target_modality=target_modality,
            k=max(k, coarse_k),
            aligner=aligner,
        )
    else:
        coarse_results = []

    if not coarse_results:
        return []

    # Confidence from stage-1 margin. High margin => rely more on primary score;
    # low margin => rely more on cross-evidence and type priors.
    primary_weight_eff = primary_weight
    evidence_multiplier = 1.0
    type_bonus_eff = type_bonus
    if confidence_gating:
        top1 = float(coarse_results[0][1])
        top2 = float(coarse_results[1][1]) if len(coarse_results) > 1 else top1
        margin = top1 - top2
        if margin_high <= margin_low:
            conf = 0.5
        else:
            conf = max(0.0, min(1.0, (margin - margin_low) / (margin_high - margin_low)))

        # Confident: trust primary more. Ambiguous: increase fusion evidence.
        primary_weight_eff = primary_weight + primary_gain * (conf - 0.5)
        primary_weight_eff = max(0.2, min(0.9, primary_weight_eff))
        evidence_multiplier = 1.15 - 0.3 * conf
        type_bonus_eff = type_bonus * (1.1 - 0.2 * conf)

    # Encode available rerank queries once.
    q_text = None
    q_io = None
    q_prog = None
    if text_query is not None and text_enc is not None:
        text_enc.eval()
        with torch.no_grad():
            q_text = text_enc.encode(text_query)
            q_text = aligner.project_text(q_text) if aligner is not None else q_text
            q_text = F.normalize(q_text, dim=-1)
    if io_query is not None and io_enc is not None:
        io_enc.eval()
        with torch.no_grad():
            q_io = io_enc.encode(io_query)
            q_io = aligner.project_io(q_io) if aligner is not None else q_io
            q_io = F.normalize(q_io, dim=-1)
    if program_query is not None and prog_enc is not None:
        prog_enc.eval()
        with torch.no_grad():
            q_prog = prog_enc.encode_single(program_query)
            q_prog = aligner.project_prog(q_prog) if aligner is not None else q_prog
            q_prog = F.normalize(q_prog, dim=-1)

    expected_type = _infer_query_type(text_query=text_query, io_query=io_query)
    bool_names = set(BOOL_TASKS.keys())

    reranked: List[Tuple[MemoryEntry, float, torch.Tensor]] = []
    for entry, coarse_score in coarse_results:
        if target_modality == Modality.PROGRAM:
            candidate = entry.program_embedding
        elif target_modality == Modality.TEXT:
            candidate = entry.text_embedding
        else:
            candidate = entry.io_embedding
        if candidate is None:
            continue
        cand = F.normalize(candidate, dim=-1)

        score = primary_weight_eff * float(coarse_score)
        if q_text is not None:
            score += evidence_multiplier * text_weight * float(torch.dot(q_text, cand).item())
        if q_io is not None:
            score += evidence_multiplier * io_weight * float(torch.dot(q_io, cand).item())
        if q_prog is not None:
            score += evidence_multiplier * program_weight * float(torch.dot(q_prog, cand).item())

        if expected_type is not None:
            candidate_type = "bool" if entry.task_name in bool_names else "int"
            if candidate_type == expected_type:
                score += type_bonus_eff

        reranked.append((entry, score, cand))

    if not reranked:
        return []

    if diversity_penalty <= 0.0:
        reranked.sort(key=lambda x: x[1], reverse=True)
        return [(e, s) for e, s, _ in reranked[: min(k, len(reranked))]]

    # Maximal Marginal Relevance style selection: keep high score while
    # discouraging near-duplicate candidates in target embedding space.
    selected: List[Tuple[MemoryEntry, float, torch.Tensor]] = []
    pool = list(reranked)
    while pool and len(selected) < k:
        best_idx = -1
        best_mmr = None
        for idx, cand_tuple in enumerate(pool):
            _entry, base_score, cand_vec = cand_tuple
            if not selected:
                mmr = base_score
            else:
                max_sim = max(float(torch.dot(cand_vec, s_vec).item()) for _, _, s_vec in selected)
                mmr = base_score - diversity_penalty * max_sim
            if best_mmr is None or mmr > best_mmr:
                best_mmr = mmr
                best_idx = idx
        selected.append(pool.pop(best_idx))

    return [(e, s) for e, s, _ in selected]


def build_memory(
    annotations,
    text_enc: "TextEncoder",
    io_enc: "IOEncoder",
    prog_enc: "EncSym",
    gold_task_names: Optional[set] = None,
    aligner=None,
) -> CrossModalMemory:
    """Build a CrossModalMemory from a list of AnnotatedTask objects.

    Pre-computes embeddings for all available modalities.
    If ``aligner`` is provided and has projection heads, stored embeddings
    are projected into the aligned space (matching how training loss is computed).
    """
    memory = CrossModalMemory()
    text_enc.eval()
    io_enc.eval()
    prog_enc.eval()
    if aligner is not None:
        if aligner.proj_text is not None:
            aligner.proj_text.eval()
            aligner.proj_io.eval()
            aligner.proj_prog.eval()

    with torch.no_grad():
        for task in annotations:
            entry = MemoryEntry(task_name=task.name)
            if gold_task_names is not None:
                entry.is_gold = task.name in gold_task_names
            elif hasattr(task, 'is_gold'):
                entry.is_gold = task.is_gold
            entry.description = task.description
            entry.io_pairs = task.io_pairs

            # Text embedding
            if task.description:
                z = text_enc.encode(task.description)
                entry.text_embedding = aligner.project_text(z) if aligner is not None else z

            # IO embedding
            if task.io_pairs:
                z = io_enc.encode(task.io_pairs)
                entry.io_embedding = aligner.project_io(z) if aligner is not None else z

            # Program embedding (use first solution if available)
            if task.solution_summaries:
                entry.program_summary = task.solution_summaries[0]
                z = prog_enc.encode_single(task.solution_summaries[0])
                entry.program_embedding = aligner.project_prog(z) if aligner is not None else z

            memory.add(entry)

    return memory
