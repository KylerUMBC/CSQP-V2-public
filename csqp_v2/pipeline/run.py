"""
run.py
------
Pipeline orchestrator — runs all stages end-to-end.

Usage (from repo root)::

    python -m csqp.pipeline.run                     # full corpus
    python -m csqp.pipeline.run --pilot 10_000_000  # ~10 MB pilot

Stages:
  0. Manifest + output folders
  1. Extract sanity check
  2. Ingest articles → spans.jsonl
  3. Encode spans → threads/ (.npz)
  4. Build anchor index → anchors/
  5. Retrieval sanity eval → stats/retrieval_eval.json
  6. Template induction → templates/
  7. Full evaluation → stats/eval.json
  8. Save bundle → artifacts/<run_name>/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .manifest import create_manifest, save_manifest
from .extract import sanity_check, iter_articles, iter_articles_capped
from .ingest import ingest_articles
from .encode_spans import encode_and_save, load_threads, suggest_thresholds
from .index import build_index_from_files, build_index, save_anchors, load_anchors
from .retrieval_eval import run_retrieval_eval
from .induce import run_induction, load_templates
from .evaluate import run_evaluation
from .bundle import save_bundle
from .ingest import iter_spans


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_EXTRACT_DIR = "data/wiki/extract"
DEFAULT_DUMP_PATH = "data/wiki/raw/simplewiki-latest-pages-articles.xml.bz2"
DEFAULT_OUTPUT_ROOT = "artifacts"
DEFAULT_RUN_NAME = "simplewiki_run1"
DEFAULT_DIMENSION = 10_000
DEFAULT_BIGRAM_WEIGHT = 0.2
# 0.0 means "auto-tune from null-distribution percentiles".
# Fallback hard-coded defaults (used only when auto-tune has no data).
DEFAULT_SENTENCE_THRESHOLD = 0.0
DEFAULT_CHUNK_THRESHOLD = 0.0
_FALLBACK_SENTENCE_THRESHOLD = 0.045
_FALLBACK_CHUNK_THRESHOLD = 0.08
DEFAULT_MAX_ANCHORS_SENTENCE = 4000
DEFAULT_MAX_ANCHORS_CHUNK = 1000
DEFAULT_SEED_SAMPLE = 10_000
DEFAULT_USE_IDF = True
DEFAULT_USE_CHAR_NGRAMS = False
DEFAULT_CHAR_NGRAM_WEIGHT = 0.3
DEFAULT_INCLUDE_TRIGRAMS = True


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    *,
    extract_dir: str = DEFAULT_EXTRACT_DIR,
    dump_path: str = DEFAULT_DUMP_PATH,
    output_root: str = DEFAULT_OUTPUT_ROOT,
    run_name: str = DEFAULT_RUN_NAME,
    dimension: int = DEFAULT_DIMENSION,
    bigram_weight: float = DEFAULT_BIGRAM_WEIGHT,
    sentence_threshold: float = DEFAULT_SENTENCE_THRESHOLD,
    chunk_threshold: float = DEFAULT_CHUNK_THRESHOLD,
    max_anchors_sentence: int = DEFAULT_MAX_ANCHORS_SENTENCE,
    max_anchors_chunk: int = DEFAULT_MAX_ANCHORS_CHUNK,
    seed_sample: int = DEFAULT_SEED_SAMPLE,
    use_idf: bool = DEFAULT_USE_IDF,
    use_char_ngrams: bool = DEFAULT_USE_CHAR_NGRAMS,
    char_ngram_weight: float = DEFAULT_CHAR_NGRAM_WEIGHT,
    include_trigrams: bool = DEFAULT_INCLUDE_TRIGRAMS,
    pilot_cap_bytes: Optional[int] = None,
    skip_eval: bool = False,
    seed: int = 42,
    rerank_alpha: float = 0.7,
) -> Dict[str, Any]:
    """
    Run the full SimpleWiki → model bundle pipeline.

    Returns a results dict with per-stage stats.
    """
    t0 = time.perf_counter()
    results: Dict[str, Any] = {}

    run_dir = Path(output_root) / run_name
    spans_path = run_dir / "spans.jsonl"
    threads_dir = run_dir / "threads"
    anchors_dir = run_dir / "anchors"
    templates_dir = run_dir / "templates"
    stats_dir = run_dir / "stats"
    bundle_dir = run_dir / "bundle"

    # Create output folders
    for d in [run_dir, threads_dir, anchors_dir, templates_dir, stats_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------
    # Stage 0: Manifest
    # ---------------------------------------------------------------
    print("=" * 60)
    print("Stage 0: Manifest")
    print("=" * 60)

    manifest = create_manifest(
        dump_path=dump_path if Path(dump_path).exists() else None,
        encoder_d=dimension,
        bigram_weight=bigram_weight,
        sentence_threshold=sentence_threshold,
        chunk_threshold=chunk_threshold,
        pilot_cap_bytes=pilot_cap_bytes,
    )
    save_manifest(manifest, run_dir)
    results["manifest"] = manifest
    print(f"  manifest saved to {run_dir / 'manifest.json'}")

    # ---------------------------------------------------------------
    # Stage 1: Extract sanity check
    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Stage 1: Extract sanity check")
    print("=" * 60)

    ext_dir = Path(extract_dir)
    if ext_dir.exists():
        sanity = sanity_check(ext_dir)
        results["extract_sanity"] = sanity
        with open(stats_dir / "extract_sanity.json", "w") as f:
            json.dump(sanity, f, indent=2)
        print(f"  {sanity['total_files']} files, "
              f"{sanity['total_articles']} articles, "
              f"avg text len {sanity['avg_text_len']:.0f}")
    else:
        print(f"  WARNING: {ext_dir} not found — skipping sanity check")
        results["extract_sanity"] = {"status": "skipped"}

    # ---------------------------------------------------------------
    # Stage 2: Ingest → spans.jsonl
    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Stage 2: Ingest articles → spans.jsonl")
    print("=" * 60)

    if ext_dir.exists():
        if pilot_cap_bytes is not None:
            articles = iter_articles_capped(ext_dir, pilot_cap_bytes)
            print(f"  pilot cap: {pilot_cap_bytes:,} bytes")
        else:
            articles = iter_articles(ext_dir)

        ingest_stats = ingest_articles(articles, spans_path)
        results["ingest"] = ingest_stats
        print(f"  {ingest_stats['total_articles']} articles → "
              f"{ingest_stats['total_spans']} spans "
              f"({ingest_stats['sentence_spans']} sent, "
              f"{ingest_stats['chunk_spans']} chunk) "
              f"in {ingest_stats['elapsed_s']:.1f}s")
    else:
        print(f"  WARNING: no extract dir — skipping ingest")
        results["ingest"] = {"status": "skipped"}

    # ---------------------------------------------------------------
    # Stage 3: Encode → threads
    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Stage 3: Encode spans → threads")
    print("=" * 60)

    if spans_path.exists():
        enc_stats = encode_and_save(
            spans_path, threads_dir,
            dimension=dimension,
            bigram_weight=bigram_weight,
            use_idf=use_idf,
            use_char_ngrams=use_char_ngrams,
            char_ngram_weight=char_ngram_weight,
            include_trigrams=include_trigrams,
        )
        results["encode"] = enc_stats
        with open(stats_dir / "encoder_stats.json", "w") as f:
            json.dump(enc_stats, f, indent=2)
        print(f"  {enc_stats['total_encoded']} threads encoded, "
              f"mean_sim={enc_stats.get('mean_sim', '?')}, "
              f"in {enc_stats['elapsed_s']:.1f}s")

        # --- auto-tune thresholds from per-level null distribution ---
        if sentence_threshold == 0.0 or chunk_threshold == 0.0:
            suggested = suggest_thresholds(enc_stats)
            if sentence_threshold == 0.0:
                sentence_threshold = suggested["sentence"]
            if chunk_threshold == 0.0:
                chunk_threshold = suggested["chunk"]

            # Print per-level diagnostics
            for lvl in ("sentence", "chunk"):
                key = f"per_level_{lvl}"
                if key in enc_stats:
                    ls = enc_stats[key]
                    print(f"  [{lvl}] null: mean={ls['mean_sim']}, "
                          f"std={ls['std_sim']}, "
                          f"p99={ls['p99']}, p999={ls['p999']}")
            print(f"  → sentence_threshold={sentence_threshold}, "
                  f"chunk_threshold={chunk_threshold}")
    else:
        print(f"  WARNING: {spans_path} not found — skipping encode")
        results["encode"] = {"status": "skipped"}
        # Use safe fallback thresholds if auto-tune couldn't run
        if sentence_threshold == 0.0:
            sentence_threshold = _FALLBACK_SENTENCE_THRESHOLD
        if chunk_threshold == 0.0:
            chunk_threshold = _FALLBACK_CHUNK_THRESHOLD

    # ---------------------------------------------------------------
    # Stage 4: Build anchor index
    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Stage 4: Build anchor index")
    print("=" * 60)

    if (threads_dir / "threads.npy").exists() or (threads_dir / "threads.npz").exists():
        span_ids, threads = load_threads(threads_dir)

        # Build span_id → level mapping
        span_levels = {}
        for sp in iter_spans(spans_path):
            span_levels[sp["span_id"]] = sp["level"]

        indexes = build_index(
            span_ids, threads, span_levels,
            sentence_threshold=sentence_threshold,
            chunk_threshold=chunk_threshold,
            max_anchors_sentence=max_anchors_sentence,
            max_anchors_chunk=max_anchors_chunk,
            seed_sample=seed_sample,
        )
        anchor_stats = save_anchors(indexes, anchors_dir)
        results["anchors"] = anchor_stats
        with open(stats_dir / "anchor_stats.json", "w") as f:
            json.dump(anchor_stats, f, indent=2)

        for level, idx in indexes.items():
            print(f"  {level}: {idx.num_anchors} anchors, "
                  f"{idx.total_items} items")
    else:
        print(f"  WARNING: no threads — skipping index build")
        results["anchors"] = {"status": "skipped"}
        indexes = {}
        span_ids = []
        threads = None

    # ---------------------------------------------------------------
    # Stage 5: Retrieval sanity eval
    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Stage 5: Retrieval sanity eval")
    print("=" * 60)

    if indexes and threads is not None:
        ret_stats = run_retrieval_eval(
            indexes, spans_path, threads, span_ids, stats_dir, seed=seed,
            rerank_alpha=rerank_alpha,
        )
        results["retrieval_eval"] = ret_stats
        sr_sent = ret_stats.get('self_retrieval_sentence', {})
        sr_chunk = ret_stats.get('self_retrieval_chunk', {})
        nb = ret_stats.get('neighbor_overlap', {})
        print(f"  neighbor quality: "
              f"bm25_agreement={nb.get('bm25_agreement', 'N/A')}, "
              f"mean_token_f1={nb.get('mean_token_f1', 'N/A')}")
        print(f"  sentence self-retrieval: "
              f"in_anchor={sr_sent.get('in_correct_anchor', 'N/A')}, "
              f"rank1_reranked={sr_sent.get('rank1_reranked', 'N/A')}")
        print(f"  chunk    self-retrieval: "
              f"in_anchor={sr_chunk.get('in_correct_anchor', 'N/A')}, "
              f"rank1_reranked={sr_chunk.get('rank1_reranked', 'N/A')}")
    else:
        print("  skipped (no indexes)")
        results["retrieval_eval"] = {"status": "skipped"}

    # ---------------------------------------------------------------
    # Stage 6: Template induction
    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Stage 6: Template induction")
    print("=" * 60)

    # Load IDF weights for IDF-weighted n-gram scoring (if cached)
    idf_for_induction = None
    idf_cache_path = threads_dir / "idf_cache.json"
    if idf_cache_path.exists():
        with open(idf_cache_path) as f:
            idf_for_induction = json.load(f)

    if indexes:
        ind_stats = run_induction(
            indexes, spans_path, templates_dir, seed=seed,
            idf_weights=idf_for_induction,
        )
        results["induction"] = ind_stats
        print(f"  {ind_stats.get('total_templates', 0)} templates induced")
    else:
        print("  skipped (no indexes)")
        results["induction"] = {"status": "skipped"}

    # ---------------------------------------------------------------
    # Stage 7: Full evaluation
    # ---------------------------------------------------------------
    if not skip_eval:
        print("\n" + "=" * 60)
        print("Stage 7: Full evaluation")
        print("=" * 60)

        if indexes and ((threads_dir / "threads.npy").exists() or (threads_dir / "threads.npz").exists()):
            eval_stats = run_evaluation(
                indexes, spans_path, threads_dir, templates_dir, stats_dir,
                seed=seed, rerank_alpha=rerank_alpha,
            )
            results["evaluation"] = eval_stats
            tc = eval_stats.get("template_coverage", {})
            print(f"  template coverage: "
                  f"{tc.get('coverage_fraction', 'N/A')}")
            print(f"  coverage@10: {tc.get('coverage@10', 'N/A')}")
            print(f"  coverage@50: {tc.get('coverage@50', 'N/A')}")
            print(f"  coverage@200: {tc.get('coverage@200', 'N/A')}")
            cr = eval_stats.get("compression", {})
            print(f"  compression ratio: "
                  f"{cr.get('compression_ratio', 'N/A')}")
        else:
            print("  skipped (no indexes or threads)")
            results["evaluation"] = {"status": "skipped"}
    else:
        print("\n  Stage 7 skipped (--skip-eval)")
        results["evaluation"] = {"status": "skipped"}

    # ---------------------------------------------------------------
    # Stage 8: Save bundle
    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Stage 8: Save bundle")
    print("=" * 60)

    templates_list = load_templates(templates_dir) if templates_dir.exists() else []
    save_bundle(
        manifest, spans_path, threads_dir,
        indexes, templates_list, stats_dir,
        bundle_dir,
    )
    results["bundle_dir"] = str(bundle_dir)

    # ---------------------------------------------------------------
    # Done
    # ---------------------------------------------------------------
    total_elapsed = time.perf_counter() - t0
    results["total_elapsed_s"] = round(total_elapsed, 1)

    print("\n" + "=" * 60)
    print(f"Pipeline complete in {total_elapsed:.1f}s")
    print(f"Bundle: {bundle_dir}")
    print("=" * 60)

    # Final summary to stats
    with open(stats_dir / "pipeline_summary.json", "w") as f:
        # Only serialise simple types
        summary = {
            k: v for k, v in results.items()
            if isinstance(v, (dict, str, int, float, bool, type(None)))
        }
        json.dump(summary, f, indent=2, default=str)

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="CSQP Pipeline: SimpleWiki → model bundle",
    )
    parser.add_argument(
        "--extract-dir", default=DEFAULT_EXTRACT_DIR,
        help=f"Path to WikiExtractor output (default: {DEFAULT_EXTRACT_DIR})",
    )
    parser.add_argument(
        "--dump-path", default=DEFAULT_DUMP_PATH,
        help="Path to raw .bz2 dump file",
    )
    parser.add_argument(
        "--output-root", default=DEFAULT_OUTPUT_ROOT,
        help=f"Root output directory (default: {DEFAULT_OUTPUT_ROOT})",
    )
    parser.add_argument(
        "--run-name", default=DEFAULT_RUN_NAME,
        help=f"Run name (default: {DEFAULT_RUN_NAME})",
    )
    parser.add_argument(
        "--pilot", type=int, default=None, metavar="BYTES",
        help="Pilot cap in bytes (e.g. 10000000 for ~10MB)",
    )
    parser.add_argument(
        "--dimension", type=int, default=DEFAULT_DIMENSION,
        help=f"HDC dimension (default: {DEFAULT_DIMENSION})",
    )
    parser.add_argument(
        "--bigram-weight", type=float, default=DEFAULT_BIGRAM_WEIGHT,
        help=f"Bigram weight λ (default: {DEFAULT_BIGRAM_WEIGHT})",
    )
    parser.add_argument(
        "--sentence-threshold", type=float, default=DEFAULT_SENTENCE_THRESHOLD,
        help="Sentence anchor threshold (0 = auto-tune from percentiles)",
    )
    parser.add_argument(
        "--chunk-threshold", type=float, default=DEFAULT_CHUNK_THRESHOLD,
        help="Chunk anchor threshold (0 = auto-tune from percentiles)",
    )
    parser.add_argument(
        "--skip-eval", action="store_true",
        help="Skip the full evaluation stage",
    )
    parser.add_argument(
        "--max-anchors-sentence", type=int, default=DEFAULT_MAX_ANCHORS_SENTENCE,
        help=f"Max anchors for sentence level (default: {DEFAULT_MAX_ANCHORS_SENTENCE})",
    )
    parser.add_argument(
        "--max-anchors-chunk", type=int, default=DEFAULT_MAX_ANCHORS_CHUNK,
        help=f"Max anchors for chunk level (default: {DEFAULT_MAX_ANCHORS_CHUNK})",
    )
    parser.add_argument(
        "--seed-sample", type=int, default=DEFAULT_SEED_SAMPLE,
        help=f"Spans used in seed phase of two-phase indexing (default: {DEFAULT_SEED_SAMPLE})",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--no-idf", action="store_true",
        help="Disable IDF token weighting (enabled by default)",
    )
    parser.add_argument(
        "--no-char-ngrams", action="store_true",
        help="Disable character n-gram token enrichment (enabled by default)",
    )
    parser.add_argument(
        "--no-trigrams", action="store_true",
        help="Disable trigram term in encoder (enabled by default)",
    )
    parser.add_argument(
        "--rerank-alpha", type=float, default=0.7,
        help="Weight for HDC similarity in reranker fusion (default: 0.7)",
    )

    args = parser.parse_args()

    run_pipeline(
        extract_dir=args.extract_dir,
        dump_path=args.dump_path,
        output_root=args.output_root,
        run_name=args.run_name,
        dimension=args.dimension,
        bigram_weight=args.bigram_weight,
        sentence_threshold=args.sentence_threshold,
        chunk_threshold=args.chunk_threshold,
        max_anchors_sentence=args.max_anchors_sentence,
        max_anchors_chunk=args.max_anchors_chunk,
        seed_sample=args.seed_sample,
        use_idf=not args.no_idf,
        use_char_ngrams=not args.no_char_ngrams,
        include_trigrams=not args.no_trigrams,
        pilot_cap_bytes=args.pilot,
        skip_eval=args.skip_eval,
        seed=args.seed,
        rerank_alpha=args.rerank_alpha,
    )


if __name__ == "__main__":
    main()
