"""
evaluate.py
-----------
Full evaluation pipeline (Step 5.7).

Computes:
  1. Template coverage fraction — what % of spans are matched by ≥ 1 template
  2. Compression proxy — weighted compression ratio across matched spans
  3. Cloze accuracy — held-out token prediction from retrieval + templates
  4. Retrieval recall — fraction of query spans with a same-doc hit

Writes stats/eval.json.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..hdc.anchors import AnchorIndex
from ..hdc.encode import encode_tokens
from ..lang.corpus import tokenize
from ..lang.templates import LangTemplate, count_matches
from .ingest import iter_spans
from .induce import load_templates
from .encode_spans import load_threads


# ---------------------------------------------------------------------------
# 0. Bridge synthesis evaluation
# ---------------------------------------------------------------------------

def eval_bridge_synthesis(
    *,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Evaluate the bridge by running bridge-guided vs generic synthesis
    on the toy task suite.  This verifies the full 3-layer integration:
    kernel ↔ bridge ↔ (session history as proxy for language/HDC).

    Returns a dict with:
      - tasks_solved_generic / tasks_solved_guided
      - total_expansion_delta
      - mean_speedup
      - per_task details
    """
    from ..tasks.toy_tasks import TRAIN_TASKS
    from ..bridge.integration import bridge_ab_evaluate, BridgeContext

    ctx = BridgeContext()
    results_list, summary = bridge_ab_evaluate(
        TRAIN_TASKS,
        ctx=ctx,
        max_size=12,
        beam_k=500,
        time_budget=5.0,
        seed=seed,
        cumulative=True,
    )

    per_task = []
    for r in results_list:
        per_task.append({
            "task": r.task_name,
            "generic_found": r.generic_found,
            "guided_found": r.guided_found,
            "generic_exp": r.generic_expansions,
            "guided_exp": r.guided_expansions,
            "delta": r.delta_expansions,
            "speedup": round(r.speedup, 3),
            "hint_phase": r.guided_in_hint_phase,
        })

    return {
        "num_tasks": summary.num_tasks,
        "generic_solved": summary.generic_solved,
        "guided_solved": summary.guided_solved,
        "total_delta": summary.total_delta,
        "mean_speedup": summary.mean_speedup,
        "mean_hint_effectiveness": summary.mean_hint_effectiveness,
        "tasks_where_hints_helped": summary.tasks_where_hints_helped,
        "per_task": per_task,
    }


# ---------------------------------------------------------------------------
# 1. Template coverage
# ---------------------------------------------------------------------------

def eval_template_coverage(
    templates: List[LangTemplate],
    spans: List[Dict],
    max_spans: int = 50_000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    What fraction of sentence spans are matched by at least one template?
    Also computes coverage@N for N in [10, 50, 200].
    """
    rng = random.Random(seed)
    sent_spans = [sp for sp in spans if sp["level"] == "sentence"]
    if len(sent_spans) > max_spans:
        sent_spans = rng.sample(sent_spans, max_spans)

    # Pre-tokenize
    tokenized_spans = [tokenize(sp["text"]) for sp in sent_spans]

    # Build per-span lowered token sets + inverted index for fast matching
    span_sets = [{t.lower() for t in seq} for seq in tokenized_spans]
    inv_index: Dict[str, set] = {}
    for idx, s in enumerate(span_sets):
        for tok in s:
            if tok not in inv_index:
                inv_index[tok] = set()
            inv_index[tok].add(idx)

    # For each template, find matching spans via inverted index
    template_hits: List[set] = [set() for _ in templates]
    for ti, tpl in enumerate(templates):
        literals = [e.lower() for e in tpl.elements if isinstance(e, str)]
        if not literals:
            # All-slot template: must scan everything (rare)
            for i, tokens in enumerate(tokenized_spans):
                if tpl.search(tokens) is not None:
                    template_hits[ti].add(i)
            continue
        # Intersect posting lists for this template's literals
        candidate_indices: Optional[set] = None
        for lit in literals:
            posting = inv_index.get(lit)
            if posting is None:
                candidate_indices = set()
                break
            if candidate_indices is None:
                candidate_indices = set(posting)
            else:
                candidate_indices = candidate_indices & posting
                if not candidate_indices:
                    break
        if candidate_indices:
            for i in candidate_indices:
                if tpl.search(tokenized_spans[i]) is not None:
                    template_hits[ti].add(i)

    # Rank templates by: global_support * literals
    scored_templates = []
    for ti, tpl in enumerate(templates):
        support = len(template_hits[ti])
        score = support * tpl.num_literals
        scored_templates.append((score, ti, tpl, template_hits[ti]))
    
    scored_templates.sort(key=lambda x: x[0], reverse=True)

    # Compute coverage@N
    def get_coverage(top_n: int) -> float:
        covered = set()
        for _, _, _, hits in scored_templates[:top_n]:
            covered.update(hits)
        return len(covered) / max(1, len(sent_spans))

    total_covered = set()
    for hits in template_hits:
        total_covered.update(hits)

    return {
        "total_spans": len(sent_spans),
        "matched_spans": len(total_covered),
        "coverage_fraction": round(len(total_covered) / max(1, len(sent_spans)), 4),
        "coverage@10": round(get_coverage(10), 4),
        "coverage@50": round(get_coverage(50), 4),
        "coverage@200": round(get_coverage(200), 4),
        "templates_with_hits": sum(1 for hits in template_hits if hits),
        "templates_total": len(templates),
    }


# ---------------------------------------------------------------------------
# 2. Compression proxy
# ---------------------------------------------------------------------------

def eval_compression_proxy(
    templates: List[LangTemplate],
    spans: List[Dict],
    max_spans: int = 50_000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Weighted compression ratio: for each matched span, the cost is
    1 (template ref) + num_slots vs raw token count.
    Unmatched spans have ratio 1.0 (no compression).
    """
    rng = random.Random(seed)
    sent_spans = [sp for sp in spans if sp["level"] == "sentence"]
    if len(sent_spans) > max_spans:
        sent_spans = rng.sample(sent_spans, max_spans)

    raw_total = 0
    compressed_total = 0

    for sp in sent_spans:
        tokens = tokenize(sp["text"])
        raw_cost = len(tokens)
        raw_total += raw_cost

        best_cost = raw_cost  # default: no compression
        for tpl in templates:
            match_res = tpl.search(tokens)
            if match_res is not None:
                # Cost = 1 (template ref) + num_slots + tokens outside the match
                start_idx, end_idx, _ = match_res
                unmatched_tokens = len(tokens) - (end_idx - start_idx)
                c = 1 + tpl.num_slots + unmatched_tokens
                if c < best_cost:
                    best_cost = c

        compressed_total += best_cost

    return {
        "raw_tokens": raw_total,
        "compressed_tokens": compressed_total,
        "compression_ratio": round(compressed_total / max(1, raw_total), 4),
    }


# ---------------------------------------------------------------------------
# 3. Cloze accuracy
# ---------------------------------------------------------------------------

def eval_cloze(
    indexes: Dict[str, AnchorIndex],
    templates: List[LangTemplate],
    spans: List[Dict],
    threads: np.ndarray,
    span_ids: List[str],
    *,
    n_queries: int = 500,
    k_retrieve: int = 10,
    seed: int = 42,
    rerank_alpha: float = 0.7,
) -> Dict[str, Any]:
    """
    Mask one token, retrieve neighbors + match templates, check
    if the masked token appears in candidates @1 and @5.
    """
    rng = random.Random(seed)
    id_to_idx = {sid: i for i, sid in enumerate(span_ids)}
    id_to_span = {sp["span_id"]: sp for sp in spans}
    sent_index = indexes.get("sentence")
    if sent_index is None:
        return {"status": "skipped", "reason": "no sentence index"}

    # Pick random sentences with ≥ 4 tokens
    eligible = [
        sp for sp in spans
        if sp["level"] == "sentence" and len(tokenize(sp["text"])) >= 4
    ]
    n_queries = min(n_queries, len(eligible))
    chosen = rng.sample(eligible, n_queries)

    correct_at_1 = 0
    correct_at_5 = 0

    for sp in chosen:
        tokens = tokenize(sp["text"])
        mask_idx = rng.randint(0, len(tokens) - 1)
        masked_token = tokens[mask_idx].lower()

        # Query with the span's pre-encoded thread
        sid = sp["span_id"]
        if sid not in id_to_idx:
            continue
        thread = threads[id_to_idx[sid]]
        
        # Use reranked query with token F1 fusion
        query_tokens = set(t.lower() for t in tokens)
        # Token bags are cached on the index via set_token_bags();
        # no need to build id_to_tokens per-query.
        results_with_scores = sent_index.query_reranked(
            thread, threads, id_to_idx, k=k_retrieve + 1,
            query_tokens=query_tokens,
            alpha=rerank_alpha
        )
        results = [r[0] for r in results_with_scores]

        candidates: List[str] = []
        seen = set()
        for rid in results:
            if rid == sid:
                continue
            if rid in id_to_span:
                r_tokens = tokenize(id_to_span[rid]["text"])
                if len(r_tokens) > mask_idx:
                    c = r_tokens[mask_idx].lower()
                    if c not in seen:
                        candidates.append(c)
                        seen.add(c)

        # Template-based candidates
        for tpl in templates:
            masked_seq = tokens[:mask_idx] + ["_"] + tokens[mask_idx + 1:]
            match_res = tpl.search(masked_seq)
            if match_res:
                bindings = match_res[2]
                for vals in bindings.values():
                    for v in vals:
                        vl = v.lower()
                        if vl not in seen:
                            candidates.append(vl)
                            seen.add(vl)

        if candidates and candidates[0] == masked_token:
            correct_at_1 += 1
        if masked_token in candidates[:5]:
            correct_at_5 += 1

    return {
        "n_queries": n_queries,
        "correct_at_1": correct_at_1,
        "correct_at_5": correct_at_5,
        "accuracy_at_1": round(correct_at_1 / max(1, n_queries), 4),
        "accuracy_at_5": round(correct_at_5 / max(1, n_queries), 4),
    }


# ---------------------------------------------------------------------------
# 4. Retrieval recall (same-doc hit)
# ---------------------------------------------------------------------------

def eval_retrieval_recall(
    indexes: Dict[str, AnchorIndex],
    spans: List[Dict],
    threads: np.ndarray,
    span_ids: List[str],
    *,
    n_queries: int = 500,
    k: int = 5,
    seed: int = 42,
    rerank_alpha: float = 0.7,
) -> Dict[str, Any]:
    """
    For a random query sentence, do top-k results include a span
    from the same document?
    """
    rng = random.Random(seed)
    id_to_idx = {sid: i for i, sid in enumerate(span_ids)}
    id_to_span = {sp["span_id"]: sp for sp in spans}
    sent_index = indexes.get("sentence")
    if sent_index is None:
        return {"status": "skipped"}

    eligible = [sp for sp in spans if sp["level"] == "sentence"]
    n_queries = min(n_queries, len(eligible))
    chosen = rng.sample(eligible, n_queries)

    same_doc_hits = 0
    for sp in chosen:
        sid = sp["span_id"]
        if sid not in id_to_idx:
            continue
        thread = threads[id_to_idx[sid]]
        
        # Use reranked query with token F1 fusion (bags cached on index)
        tokens = tokenize(sp["text"])
        query_tokens = set(t.lower() for t in tokens)
        
        results_with_scores = sent_index.query_reranked(
            thread, threads, id_to_idx, k=k + 1,
            query_tokens=query_tokens,
            alpha=rerank_alpha
        )
        results = [r[0] for r in results_with_scores]
        
        for rid in results:
            if rid == sid:
                continue
            if rid in id_to_span and id_to_span[rid].get("doc_id") == sp.get("doc_id"):
                same_doc_hits += 1
                break

    return {
        "n_queries": n_queries,
        "same_doc_hits": same_doc_hits,
        "same_doc_hit_rate": round(same_doc_hits / max(1, n_queries), 4),
    }


def generate_template_report(
    templates: List[LangTemplate],
    spans: List[Dict],
    output_dir: str | Path,
    seed: int = 42,
) -> None:
    """
    Generate a usefulness report for templates.
    Ranks templates by global_support * literals.
    Prints top 10 templates with examples.
    """
    rng = random.Random(seed)
    sent_spans = [sp for sp in spans if sp["level"] == "sentence"]
    
    # Sample 5k sentences for global support
    sample_size = min(5000, len(sent_spans))
    sample_spans = rng.sample(sent_spans, sample_size)
    tokenized_sample = [(sp["text"], tokenize(sp["text"])) for sp in sample_spans]

    # Build inverted index for fast matching
    sample_sets = [{t.lower() for t in toks} for _, toks in tokenized_sample]
    report_inv: Dict[str, set] = {}
    for idx, s in enumerate(sample_sets):
        for tok in s:
            if tok not in report_inv:
                report_inv[tok] = set()
            report_inv[tok].add(idx)

    print("\n" + "=" * 60)
    print("Template Usefulness Report (Top 10)")
    print("=" * 60)

    scored_templates = []
    for ti, tpl in enumerate(templates):
        # Calculate global support on the 5k sample using inverted index
        literals = [e.lower() for e in tpl.elements if isinstance(e, str)]
        if literals:
            candidate_indices: Optional[set] = None
            for lit in literals:
                posting = report_inv.get(lit)
                if posting is None:
                    candidate_indices = set()
                    break
                if candidate_indices is None:
                    candidate_indices = set(posting)
                else:
                    candidate_indices = candidate_indices & posting
                    if not candidate_indices:
                        break
        else:
            candidate_indices = set(range(len(tokenized_sample)))
        
        global_hits = []
        if candidate_indices:
            for idx in candidate_indices:
                text, tokens = tokenized_sample[idx]
                match_res = tpl.search(tokens)
                if match_res is not None:
                    global_hits.append((text, match_res[2]))  # (text, bindings)
        
        support = len(global_hits)
        score = support * tpl.num_literals
        
        # Get anchor support from provenance if available
        anchor_support = tpl.provenance.get("support", 0)
        if not anchor_support and "stats" in tpl.provenance:
            anchor_support = tpl.provenance["stats"].get("support", 0)
            
        scored_templates.append({
            "template": tpl,
            "score": score,
            "global_support": support,
            "anchor_support": anchor_support,
            "literals": tpl.num_literals,
            "hits": global_hits
        })

    scored_templates.sort(key=lambda x: x["score"], reverse=True)

    for i, item in enumerate(scored_templates[:10]):
        tpl = item["template"]
        print(f"\n#{i+1} Score: {item['score']} | Literals: {item['literals']} | "
              f"Anchor Support: {item['anchor_support']} | Global Support (5k): {item['global_support']}")
        print(f"Template: {tpl.render()}")
        
        if item["hits"]:
            print("Examples:")
            # Show up to 3 examples
            for text, bindings in item["hits"][:3]:
                # Format bindings for display
                bind_str = ", ".join(f"{k}='{' '.join(v)}'" for k, v in bindings.items())
                print(f"  - \"{text}\"")
                if bind_str:
                    print(f"    Bindings: {bind_str}")
        else:
            print("  (No matches in 5k sample)")

    # Save full report to file
    report_path = Path(output_dir) / "template_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Template Usefulness Report\n")
        f.write("==========================\n\n")
        for i, item in enumerate(scored_templates):
            tpl = item["template"]
            f.write(f"#{i+1} Score: {item['score']} | Literals: {item['literals']} | "
                    f"Anchor Support: {item['anchor_support']} | Global Support (5k): {item['global_support']}\n")
            f.write(f"Template: {tpl.render()}\n")
            if item["hits"]:
                f.write("Examples:\n")
                for text, bindings in item["hits"][:3]:
                    bind_str = ", ".join(f"{k}='{' '.join(v)}'" for k, v in bindings.items())
                    f.write(f"  - \"{text}\"\n")
                    if bind_str:
                        f.write(f"    Bindings: {bind_str}\n")
            f.write("\n")


# ---------------------------------------------------------------------------
# Pipeline entry
# ---------------------------------------------------------------------------

def run_evaluation(
    indexes: Dict[str, AnchorIndex],
    spans_path: str | Path,
    threads_dir: str | Path,
    template_dir: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 42,
    rerank_alpha: float = 0.7,
) -> Dict[str, Any]:
    """
    Run full eval pipeline and write stats/eval.json.
    """
    t0 = time.perf_counter()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("  [eval] loading data ...")
    spans = list(iter_spans(spans_path))
    span_ids, threads = load_threads(threads_dir)
    templates = load_templates(template_dir)

    # Populate per-payload token bag cache on the sentence index so
    # query_reranked can skip ad-hoc tokenization during F1 fusion.
    id_to_span = {sp["span_id"]: sp for sp in spans}
    sent_index = indexes.get("sentence")
    if sent_index is not None and not sent_index._token_bags:
        print("  [eval] caching token bags for rerank F1 fusion ...")
        bags: Dict[str, set] = {}
        for sp in spans:
            if sp["level"] == "sentence":
                bags[sp["span_id"]] = {t.lower() for t in tokenize(sp["text"])}
        sent_index.set_token_bags(bags)

    results: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    print("  [eval] template coverage ...")
    results["template_coverage"] = eval_template_coverage(templates, spans, seed=seed)

    print("  [eval] compression proxy ...")
    results["compression"] = eval_compression_proxy(templates, spans, seed=seed)

    print("  [eval] cloze accuracy ...")
    results["cloze"] = eval_cloze(
        indexes, templates, spans, threads, span_ids, seed=seed,
        rerank_alpha=rerank_alpha,
    )

    print("  [eval] retrieval recall ...")
    results["retrieval_recall"] = eval_retrieval_recall(
        indexes, spans, threads, span_ids, seed=seed,
        rerank_alpha=rerank_alpha,
    )

    print("  [eval] bridge integration check ...")
    results["bridge_eval"] = eval_bridge_synthesis(seed=seed)

    print("  [eval] generating template report ...")
    generate_template_report(templates, spans, output_dir, seed=seed)

    elapsed = time.perf_counter() - t0
    results["elapsed_s"] = round(elapsed, 1)

    with open(out / "eval.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"  [eval] done in {elapsed:.1f}s")
    return results
