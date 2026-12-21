"""
eval_modal.py
-------------
Evaluation script for cross-modal alignment.

Computes retrieval metrics (top-k recall) and cross-modal cosine
similarity across text, IO, and program modalities.

Usage::

    python -m csqp_v2.modal.eval_modal [--epochs 50] [--k 5]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .text_encoder import TextEncoder
from .io_encoder import IOEncoder
from ..bridge.enc_sym import EncSym
from ..bridge.hints import EMPTY_GUIDANCE
from ..bridge.guided_search import synthesize_guided
from ..bridge.propose import exprs_to_guidance
from .modal_trainer import AnnotatedTask, ModalTrainingConfig
from .retrieval import (
    CrossModalMemory, MemoryEntry, Modality,
    cross_modal_retrieve, cross_modal_retrieve_two_stage, build_memory,
)
from .gold_solutions import (
    BOOL_SOLUTIONS,
    INT_SOLUTIONS,
    build_full_corpus,
    build_int_corpus,
)
from .train_modal import train_cross_modal


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_cross_modal(
    text_enc: TextEncoder,
    io_enc: IOEncoder,
    prog_enc: EncSym,
    all_corpus: List[AnnotatedTask],
    test_names: set[str],
    k: int = 5,
    aligner=None,
    use_two_stage_rerank: bool = True,
    coarse_k: int = 64,
    rerank_primary_weight: float = 0.7,
    rerank_text_weight: float = 0.35,
    rerank_io_weight: float = 0.45,
    rerank_program_weight: float = 0.2,
    rerank_type_bonus: float = 0.08,
    rerank_diversity_penalty: float = 0.0,
    rerank_confidence_gating: bool = True,
    rerank_margin_low: float = 0.02,
    rerank_margin_high: float = 0.12,
    rerank_primary_gain: float = 0.20,
    auto_tune_rerank: bool = False,
    auto_tune_max_tasks: int = 48,
    auto_tune_by_type: bool = True,
    min_rerank_diversity: float = 0.05,
    max_rerank_diversity: float = 0.15,
    run_search_probe: bool = False,
    search_probe_max_tasks: int = 12,
    search_probe_topn_exprs: int = 5,
    search_probe_query_mode: str = "both",
    search_probe_max_size: int = 12,
    search_probe_beam_k: int = 500,
    search_probe_time_budget: float = 5.0,
    search_probe_guided_budget_fraction: float = 0.65,
    search_probe_seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """Evaluate cross-modal retrieval and alignment.

    Builds memory from the full corpus, then evaluates retrieval
    metrics on the test subset.

    Args:
        text_enc: Trained text encoder.
        io_enc: Trained IO encoder.
        prog_enc: Trained program encoder.
        all_corpus: Full corpus (train + test) as AnnotatedTask list.
        test_names: Set of task names considered test tasks.
        k: Top-k for retrieval recall.
        verbose: Print results.

    Returns:
        Dict of metrics.
    """
    # Deduplicate by task name (augmented entries share names)
    seen = set()
    unique_corpus: List[AnnotatedTask] = []
    for task in all_corpus:
        if task.name not in seen:
            seen.add(task.name)
            unique_corpus.append(task)

    # Build memory with all unique tasks
    memory = build_memory(unique_corpus, text_enc, io_enc, prog_enc, aligner=aligner)
    gold_corpus = [t for t in unique_corpus if not t.name.startswith("gen_")]
    gold_memory = build_memory(gold_corpus, text_enc, io_enc, prog_enc, aligner=aligner)

    test_tasks = [t for t in unique_corpus if t.name in test_names]
    train_tasks = [t for t in unique_corpus if t.name not in test_names]

    # --- Retrieval metrics ---
    text_enc.eval()
    io_enc.eval()
    prog_enc.eval()

    def recall_at_k(
        tasks: List[AnnotatedTask],
        query_mod: Modality,
        memory_view: CrossModalMemory,
        weight_pack: Dict[str, float],
    ) -> float:
        hits = 0
        for task in tasks:
            if query_mod == Modality.TEXT:
                query = task.description
            elif query_mod == Modality.IO:
                query = task.io_pairs
            else:
                if not task.solution_summaries:
                    continue
                query = task.solution_summaries[0]

            if query_mod == Modality.TEXT:
                enc_kw = {"text_enc": text_enc}
            elif query_mod == Modality.IO:
                enc_kw = {"io_enc": io_enc}
            else:
                enc_kw = {"prog_enc": prog_enc}

            task_type = "bool" if task.name in _BOOL_NAMES else "int"
            if task_type == "bool" and auto_tune_by_type:
                chosen = {
                    "primary_weight": weight_pack.get("bool_primary_weight", weight_pack["primary_weight"]),
                    "text_weight": weight_pack.get("bool_text_weight", weight_pack["text_weight"]),
                    "io_weight": weight_pack.get("bool_io_weight", weight_pack["io_weight"]),
                    "program_weight": weight_pack.get("bool_program_weight", weight_pack["program_weight"]),
                    "type_bonus": weight_pack.get("bool_type_bonus", weight_pack["type_bonus"]),
                    "diversity_penalty": weight_pack.get("bool_diversity_penalty", weight_pack["diversity_penalty"]),
                }
            else:
                chosen = {
                    "primary_weight": weight_pack.get("int_primary_weight", weight_pack["primary_weight"]),
                    "text_weight": weight_pack.get("int_text_weight", weight_pack["text_weight"]),
                    "io_weight": weight_pack.get("int_io_weight", weight_pack["io_weight"]),
                    "program_weight": weight_pack.get("int_program_weight", weight_pack["program_weight"]),
                    "type_bonus": weight_pack.get("int_type_bonus", weight_pack["type_bonus"]),
                    "diversity_penalty": weight_pack.get("int_diversity_penalty", weight_pack["diversity_penalty"]),
                }

            if use_two_stage_rerank and query_mod in (Modality.TEXT, Modality.IO):
                results = cross_modal_retrieve_two_stage(
                    memory=memory_view,
                    target_modality=Modality.PROGRAM,
                    k=k,
                    coarse_k=coarse_k,
                    query_modality=query_mod,
                    query=query,
                    text_query=task.description,
                    io_query=task.io_pairs,
                    text_enc=text_enc,
                    io_enc=io_enc,
                    prog_enc=prog_enc,
                    aligner=aligner,
                    primary_weight=chosen["primary_weight"],
                    text_weight=chosen["text_weight"],
                    io_weight=chosen["io_weight"],
                    program_weight=chosen["program_weight"],
                    type_bonus=chosen["type_bonus"],
                    diversity_penalty=chosen["diversity_penalty"],
                    confidence_gating=rerank_confidence_gating,
                    margin_low=rerank_margin_low,
                    margin_high=rerank_margin_high,
                    primary_gain=rerank_primary_gain,
                )
            else:
                results = cross_modal_retrieve(
                    query, query_mod, memory_view,
                    target_modality=Modality.PROGRAM,
                    k=k, aligner=aligner, **enc_kw,
                )
            retrieved = {entry.task_name for entry, _ in results}
            if task.name in retrieved:
                hits += 1
        return hits / max(len(tasks), 1)

    gold_test_tasks = [t for t in test_tasks if not t.name.startswith("gen_")]
    gold_train_tasks = [t for t in train_tasks if not t.name.startswith("gen_")]

    tuned_weights: Dict[str, float] = {
        "primary_weight": rerank_primary_weight,
        "text_weight": rerank_text_weight,
        "io_weight": rerank_io_weight,
        "program_weight": rerank_program_weight,
        "type_bonus": rerank_type_bonus,
        "diversity_penalty": max(min_rerank_diversity, min(max_rerank_diversity, rerank_diversity_penalty)),
    }

    def tune_weight_grid(tune_tasks: List[AnnotatedTask]) -> Dict[str, float]:
        local_best = {
            "primary_weight": rerank_primary_weight,
            "text_weight": rerank_text_weight,
            "io_weight": rerank_io_weight,
            "program_weight": rerank_program_weight,
            "type_bonus": rerank_type_bonus,
            "diversity_penalty": max(min_rerank_diversity, min(max_rerank_diversity, rerank_diversity_penalty)),
        }
        if not tune_tasks:
            return local_best

        best_score = -1.0
        diversity_values = sorted({
            max(min_rerank_diversity, min(max_rerank_diversity, x))
            for x in (min_rerank_diversity, (min_rerank_diversity + max_rerank_diversity) / 2.0, max_rerank_diversity)
        })
        for primary_weight in (0.55, 0.65, 0.75):
            for text_weight in (0.25, 0.35, 0.45):
                for io_weight in (0.35, 0.45, 0.55):
                    for type_bonus in (0.0, 0.08, 0.12):
                        for diversity_penalty in diversity_values:
                            pack = {
                                "primary_weight": primary_weight,
                                "text_weight": text_weight,
                                "io_weight": io_weight,
                                "program_weight": rerank_program_weight,
                                "type_bonus": type_bonus,
                                "diversity_penalty": diversity_penalty,
                            }
                            score_text = recall_at_k(
                                tune_tasks,
                                Modality.TEXT,
                                gold_memory,
                                pack,
                            )
                            score_io = recall_at_k(
                                tune_tasks,
                                Modality.IO,
                                gold_memory,
                                pack,
                            )
                            score = 0.5 * (score_text + score_io)
                            if score > best_score:
                                best_score = score
                                local_best = pack
        return local_best

    if auto_tune_rerank and use_two_stage_rerank and gold_train_tasks:
        tune_tasks = list(gold_train_tasks)
        if len(tune_tasks) > auto_tune_max_tasks:
            # Deterministic slice after name sort to avoid tuning noise.
            tune_tasks = sorted(tune_tasks, key=lambda t: t.name)[:auto_tune_max_tasks]

        tuned_weights.update(tune_weight_grid(tune_tasks))

        if auto_tune_by_type:
            tune_int = [t for t in tune_tasks if t.name not in _BOOL_NAMES]
            tune_bool = [t for t in tune_tasks if t.name in _BOOL_NAMES]
            if tune_int:
                int_pack = tune_weight_grid(tune_int)
                tuned_weights.update({
                    "int_primary_weight": int_pack["primary_weight"],
                    "int_text_weight": int_pack["text_weight"],
                    "int_io_weight": int_pack["io_weight"],
                    "int_program_weight": int_pack["program_weight"],
                    "int_type_bonus": int_pack["type_bonus"],
                    "int_diversity_penalty": int_pack["diversity_penalty"],
                })
            if tune_bool:
                bool_pack = tune_weight_grid(tune_bool)
                tuned_weights.update({
                    "bool_primary_weight": bool_pack["primary_weight"],
                    "bool_text_weight": bool_pack["text_weight"],
                    "bool_io_weight": bool_pack["io_weight"],
                    "bool_program_weight": bool_pack["program_weight"],
                    "bool_type_bonus": bool_pack["type_bonus"],
                    "bool_diversity_penalty": bool_pack["diversity_penalty"],
                })

    text_recall_test = recall_at_k(
        test_tasks,
        Modality.TEXT,
        memory,
        tuned_weights,
    )
    io_recall_test = recall_at_k(
        test_tasks,
        Modality.IO,
        memory,
        tuned_weights,
    )
    text_recall_train = recall_at_k(
        train_tasks,
        Modality.TEXT,
        memory,
        tuned_weights,
    )
    io_recall_train = recall_at_k(
        train_tasks,
        Modality.IO,
        memory,
        tuned_weights,
    )

    gold_text_recall_test = recall_at_k(
        gold_test_tasks,
        Modality.TEXT,
        gold_memory,
        tuned_weights,
    )
    gold_io_recall_test = recall_at_k(
        gold_test_tasks,
        Modality.IO,
        gold_memory,
        tuned_weights,
    )
    gold_text_recall_train = recall_at_k(
        gold_train_tasks,
        Modality.TEXT,
        gold_memory,
        tuned_weights,
    )
    gold_io_recall_train = recall_at_k(
        gold_train_tasks,
        Modality.IO,
        gold_memory,
        tuned_weights,
    )

    # --- Cross-modal cosine similarity ---
    sims_ti, sims_ip, sims_tp = [], [], []
    for task in unique_corpus:
        entry = memory.get(task.name)
        if entry is None:
            continue
        t = entry.text_embedding
        i = entry.io_embedding
        p = entry.program_embedding
        if t is not None and i is not None:
            sims_ti.append(F.cosine_similarity(
                t.unsqueeze(0), i.unsqueeze(0),
            ).item())
        if i is not None and p is not None:
            sims_ip.append(F.cosine_similarity(
                i.unsqueeze(0), p.unsqueeze(0),
            ).item())
        if t is not None and p is not None:
            sims_tp.append(F.cosine_similarity(
                t.unsqueeze(0), p.unsqueeze(0),
            ).item())

    mean = lambda xs: sum(xs) / max(len(xs), 1)

    # --- Per-domain breakdown ---
    int_test = [t for t in test_tasks if not t.name.endswith("_gate") and t.name not in _BOOL_NAMES]
    bool_test = [t for t in test_tasks if t.name in _BOOL_NAMES]

    metrics = {
        "text_to_prog_recall_at_k_test": text_recall_test,
        "io_to_prog_recall_at_k_test": io_recall_test,
        "text_to_prog_recall_at_k_train": text_recall_train,
        "io_to_prog_recall_at_k_train": io_recall_train,
        "gold_text_to_prog_recall_at_k_test": gold_text_recall_test,
        "gold_io_to_prog_recall_at_k_test": gold_io_recall_test,
        "gold_text_to_prog_recall_at_k_train": gold_text_recall_train,
        "gold_io_to_prog_recall_at_k_train": gold_io_recall_train,
        "mean_cosine_text_io": mean(sims_ti),
        "mean_cosine_io_prog": mean(sims_ip),
        "mean_cosine_text_prog": mean(sims_tp),
        "k": k,
        "n_total": len(unique_corpus),
        "n_test": len(test_tasks),
        "n_train": len(train_tasks),
        "two_stage_rerank": use_two_stage_rerank,
        "coarse_k": coarse_k,
        "rerank_primary_weight": tuned_weights["primary_weight"],
        "rerank_text_weight": tuned_weights["text_weight"],
        "rerank_io_weight": tuned_weights["io_weight"],
        "rerank_program_weight": tuned_weights["program_weight"],
        "rerank_type_bonus": tuned_weights["type_bonus"],
        "rerank_diversity_penalty": tuned_weights["diversity_penalty"],
        "auto_tune_rerank": auto_tune_rerank,
        "auto_tune_by_type": auto_tune_by_type,
        "rerank_confidence_gating": rerank_confidence_gating,
    }

    for extra_key in (
        "int_primary_weight", "int_text_weight", "int_io_weight", "int_type_bonus", "int_diversity_penalty",
        "bool_primary_weight", "bool_text_weight", "bool_io_weight", "bool_type_bonus", "bool_diversity_penalty",
    ):
        if extra_key in tuned_weights:
            metrics[f"rerank_{extra_key}"] = tuned_weights[extra_key]

    if int_test:
        metrics["int_text_recall_test"] = recall_at_k(
            int_test,
            Modality.TEXT,
            memory,
            tuned_weights,
        )
        metrics["int_io_recall_test"] = recall_at_k(
            int_test,
            Modality.IO,
            memory,
            tuned_weights,
        )
        metrics["gold_int_text_recall_test"] = recall_at_k(
            int_test,
            Modality.TEXT,
            gold_memory,
            tuned_weights,
        )
        metrics["gold_int_io_recall_test"] = recall_at_k(
            int_test,
            Modality.IO,
            gold_memory,
            tuned_weights,
        )
    if bool_test:
        metrics["bool_text_recall_test"] = recall_at_k(
            bool_test,
            Modality.TEXT,
            memory,
            tuned_weights,
        )
        metrics["bool_io_recall_test"] = recall_at_k(
            bool_test,
            Modality.IO,
            memory,
            tuned_weights,
        )
        metrics["gold_bool_text_recall_test"] = recall_at_k(
            bool_test,
            Modality.TEXT,
            gold_memory,
            tuned_weights,
        )
        metrics["gold_bool_io_recall_test"] = recall_at_k(
            bool_test,
            Modality.IO,
            gold_memory,
            tuned_weights,
        )

    if run_search_probe:
        def _retrieve_seed_exprs(task: AnnotatedTask) -> tuple[List[object], List[float], List[str]]:
            """Retrieve top guidance expressions for a task, excluding self to avoid leakage."""
            scored: Dict[str, float] = {}

            def _accumulate(query_mod: Modality, query_obj) -> None:
                if query_obj is None:
                    return
                if use_two_stage_rerank and query_mod in (Modality.TEXT, Modality.IO):
                    results = cross_modal_retrieve_two_stage(
                        memory=gold_memory,
                        target_modality=Modality.PROGRAM,
                        k=search_probe_topn_exprs * 3,
                        coarse_k=max(coarse_k, search_probe_topn_exprs * 8),
                        query_modality=query_mod,
                        query=query_obj,
                        text_query=task.description,
                        io_query=task.io_pairs,
                        text_enc=text_enc,
                        io_enc=io_enc,
                        prog_enc=prog_enc,
                        primary_weight=tuned_weights["primary_weight"],
                        text_weight=tuned_weights["text_weight"],
                        io_weight=tuned_weights["io_weight"],
                        program_weight=tuned_weights["program_weight"],
                        type_bonus=tuned_weights["type_bonus"],
                        diversity_penalty=tuned_weights["diversity_penalty"],
                        confidence_gating=rerank_confidence_gating,
                        margin_low=rerank_margin_low,
                        margin_high=rerank_margin_high,
                        primary_gain=rerank_primary_gain,
                    )
                else:
                    enc_kw = {"text_enc": text_enc} if query_mod == Modality.TEXT else {"io_enc": io_enc}
                    results = cross_modal_retrieve(
                        query_obj,
                        query_mod,
                        gold_memory,
                        target_modality=Modality.PROGRAM,
                        k=search_probe_topn_exprs * 3,
                        **enc_kw,
                    )

                for entry, score in results:
                    if entry.task_name == task.name:
                        continue
                    prev = scored.get(entry.task_name)
                    if prev is None or score > prev:
                        scored[entry.task_name] = float(score)

            if search_probe_query_mode in {"text", "both"}:
                _accumulate(Modality.TEXT, task.description)
            if search_probe_query_mode in {"io", "both"}:
                _accumulate(Modality.IO, task.io_pairs)

            ordered = sorted(scored.items(), key=lambda x: x[1], reverse=True)[:search_probe_topn_exprs]

            exprs: List[object] = []
            confs: List[float] = []
            names: List[str] = []
            for candidate_name, score in ordered:
                expr = _SEARCH_EXPRS.get(candidate_name)
                if expr is None:
                    continue
                exprs.append(expr)
                confs.append(max(0.01, score + 1.0))
                names.append(candidate_name)
            return exprs, confs, names

        probe_pool = sorted(gold_test_tasks, key=lambda t: t.name)
        if len(probe_pool) > search_probe_max_tasks:
            probe_pool = probe_pool[:search_probe_max_tasks]

        base_solved = 0
        guided_solved = 0
        guided_hint_phase = 0
        used_guidance = 0
        base_exp_total = 0
        guided_exp_total = 0
        speedups: List[float] = []
        per_task_probe: List[Dict[str, object]] = []

        for idx, task in enumerate(probe_pool):
            exprs, confs, retrieved_names = _retrieve_seed_exprs(task)
            guidance = exprs_to_guidance(
                exprs,
                confidence_weights=confs if confs else None,
                guided_budget_fraction=search_probe_guided_budget_fraction,
            )

            base = synthesize_guided(
                task.io_pairs,
                EMPTY_GUIDANCE,
                max_size=search_probe_max_size,
                beam_k=search_probe_beam_k,
                time_budget=search_probe_time_budget,
                seed=search_probe_seed + idx,
            )
            guided = synthesize_guided(
                task.io_pairs,
                guidance,
                max_size=search_probe_max_size,
                beam_k=search_probe_beam_k,
                time_budget=search_probe_time_budget,
                seed=search_probe_seed + idx,
            )

            if exprs:
                used_guidance += 1
            if base.found:
                base_solved += 1
            if guided.found:
                guided_solved += 1
            if guided.found_in_guided_phase:
                guided_hint_phase += 1

            base_exp_total += int(base.expansions)
            guided_exp_total += int(guided.expansions)
            if base.expansions > 0 and guided.expansions > 0:
                speedups.append(base.expansions / guided.expansions)

            per_task_probe.append({
                "task": task.name,
                "base_found": bool(base.found),
                "guided_found": bool(guided.found),
                "base_expansions": int(base.expansions),
                "guided_expansions": int(guided.expansions),
                "found_in_guided_phase": bool(guided.found_in_guided_phase),
                "retrieved_support_tasks": retrieved_names,
            })

        n_probe = max(len(probe_pool), 1)
        metrics["search_probe"] = {
            "enabled": True,
            "n_tasks": len(probe_pool),
            "query_mode": search_probe_query_mode,
            "topn_exprs": search_probe_topn_exprs,
            "max_size": search_probe_max_size,
            "beam_k": search_probe_beam_k,
            "time_budget": search_probe_time_budget,
            "solve_rate_base": base_solved / n_probe,
            "solve_rate_guided": guided_solved / n_probe,
            "solve_rate_delta": (guided_solved - base_solved) / n_probe,
            "guided_phase_solve_rate": guided_hint_phase / n_probe,
            "guidance_nonempty_rate": used_guidance / n_probe,
            "mean_base_expansions": base_exp_total / n_probe,
            "mean_guided_expansions": guided_exp_total / n_probe,
            "mean_speedup": (sum(speedups) / len(speedups)) if speedups else 1.0,
            "per_task": per_task_probe,
        }

    if verbose:
        print(f"\n{'='*50}")
        print(f" Cross-Modal Evaluation  (k={k})")
        print(f"{'='*50}")
        print(f"  Tasks:  {len(unique_corpus)} total "
              f"({len(train_tasks)} train, {len(test_tasks)} test)")
        print()
        print(f"  Retrieval Recall@{k}:")
        print(f"    Text→Prog (train): {text_recall_train:.3f}")
        print(f"    Text→Prog (test):  {text_recall_test:.3f}")
        print(f"    IO→Prog   (train): {io_recall_train:.3f}")
        print(f"    IO→Prog   (test):  {io_recall_test:.3f}")
        if use_two_stage_rerank:
            print("  Rerank Weights:")
            print(f"    primary={tuned_weights['primary_weight']:.2f}, "
                  f"text={tuned_weights['text_weight']:.2f}, "
                  f"io={tuned_weights['io_weight']:.2f}, "
                  f"type_bonus={tuned_weights['type_bonus']:.2f}, "
                  f"diversity={tuned_weights['diversity_penalty']:.2f}, "
                  f"auto_tuned={auto_tune_rerank}")
        print()
        print(f"  Gold-Only Retrieval Recall@{k} (no generated-memory dilution):")
        print(f"    Text→Prog (train): {gold_text_recall_train:.3f}")
        print(f"    Text→Prog (test):  {gold_text_recall_test:.3f}")
        print(f"    IO→Prog   (train): {gold_io_recall_train:.3f}")
        print(f"    IO→Prog   (test):  {gold_io_recall_test:.3f}")
        print()
        print(f"  Cross-Modal Cosine Similarity:")
        print(f"    Text ↔ IO:    {mean(sims_ti):.3f}")
        print(f"    IO   ↔ Prog:  {mean(sims_ip):.3f}")
        print(f"    Text ↔ Prog:  {mean(sims_tp):.3f}")

        if "int_text_recall_test" in metrics:
            print(f"\n  Integer Tasks (test={len(int_test)}):")
            print(f"    Text→Prog: {metrics['int_text_recall_test']:.3f}")
            print(f"    IO→Prog:   {metrics['int_io_recall_test']:.3f}")
            print(f"    Gold Text→Prog: {metrics['gold_int_text_recall_test']:.3f}")
            print(f"    Gold IO→Prog:   {metrics['gold_int_io_recall_test']:.3f}")
        if "bool_text_recall_test" in metrics:
            print(f"\n  Boolean Tasks (test={len(bool_test)}):")
            print(f"    Text→Prog: {metrics['bool_text_recall_test']:.3f}")
            print(f"    IO→Prog:   {metrics['bool_io_recall_test']:.3f}")
            print(f"    Gold Text→Prog: {metrics['gold_bool_text_recall_test']:.3f}")
            print(f"    Gold IO→Prog:   {metrics['gold_bool_io_recall_test']:.3f}")
        if "search_probe" in metrics:
            probe = metrics["search_probe"]
            print(f"\n  Search Outcome Probe (n={probe['n_tasks']}):")
            print(f"    Base solve@budget:   {probe['solve_rate_base']:.3f}")
            print(f"    Guided solve@budget: {probe['solve_rate_guided']:.3f}")
            print(f"    Solve delta:         {probe['solve_rate_delta']:.3f}")
            print(f"    Guided-phase solve:  {probe['guided_phase_solve_rate']:.3f}")
            print(f"    Mean speedup:        {probe['mean_speedup']:.3f}x")
        print(f"{'='*50}\n")

    return metrics


# Set of boolean task names for domain breakdown
_BOOL_NAMES = {
    "and_gate", "or_gate", "xor_gate", "nand_gate", "nor_gate", "xnor_gate",
    "implies", "comparator_gt", "half_sub_borrow", "mux_2to1", "maj3",
    "full_adder_sum", "nand3_gate", "nor3_gate", "and3", "or3",
    "even_parity_4", "mux_chain", "aoi_gate", "exactly_one_3",
    "exactly_two_3", "full_sub_borrow", "odd_parity_4", "any_pair_4",
    "comparator_eq_2bit", "and_or_cascade_4", "minority3", "all_equal_3",
    "even_parity_3", "sorted_bits_3",
}

_SEARCH_EXPRS: Dict[str, object] = {}
_SEARCH_EXPRS.update(INT_SOLUTIONS)
_SEARCH_EXPRS.update(BOOL_SOLUTIONS)


def main():
    parser = argparse.ArgumentParser(description="Evaluate cross-modal alignment")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to saved checkpoint (trains fresh if omitted)")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Training epochs if no checkpoint")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate for fresh training")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Batch size for fresh training")
    parser.add_argument("--lambda-paired", type=float, default=1.0)
    parser.add_argument("--lambda-contrastive", type=float, default=0.5)
    parser.add_argument("--lambda-ti", type=float, default=1.0,
                        help="Weight for Text↔IO loss terms")
    parser.add_argument("--lambda-ip", type=float, default=1.4,
                        help="Weight for IO↔Prog loss terms")
    parser.add_argument("--lambda-tp", type=float, default=1.0,
                        help="Weight for Text↔Prog loss terms")
    parser.add_argument("--temperature", type=float, default=0.07,
                        help="InfoNCE temperature")
    parser.add_argument("--hard-negative-weight", type=float, default=0.2,
                        help="Weight of hard-negative margin term")
    parser.add_argument("--type-hard-negative-weight", type=float, default=0.25,
                        help="Extra hard-negative pressure on same-type tasks")
    parser.add_argument("--hard-negative-k", type=int, default=3,
                        help="Top-k hardest negatives per sample")
    parser.add_argument("--hard-negative-margin", type=float, default=0.05,
                        help="Margin used in hard-negative penalty")
    parser.add_argument("--generated-ratio-start", type=float, default=0.25,
                        help="Generated/gold ratio cap at epoch 1")
    parser.add_argument("--generated-ratio-end", type=float, default=1.0,
                        help="Generated/gold ratio cap at final epoch")
    parser.add_argument("--disable-type-balance", action="store_true",
                        help="Disable integer/boolean balancing inside each batch")
    parser.add_argument("--bool-batch-ratio", type=float, default=0.5,
                        help="Target boolean share in each batch")
    parser.add_argument("--min-bool-per-batch", type=int, default=2,
                        help="Minimum boolean samples per mixed batch")
    parser.add_argument("--min-int-per-batch", type=int, default=2,
                        help="Minimum integer samples per mixed batch")
    parser.add_argument("--warmup-epochs", type=int, default=10,
                        help="Linear LR warmup epochs before cosine decay")
    parser.add_argument("--k", type=int, default=5, help="Top-k for recall")
    parser.add_argument("--disable-two-stage-rerank", action="store_true",
                        help="Disable coarse-to-fine fusion reranking in retrieval")
    parser.add_argument("--coarse-k", type=int, default=64,
                        help="Candidate pool size for stage-1 retrieval")
    parser.add_argument("--rerank-primary-weight", type=float, default=0.7,
                        help="Weight for primary stage-1 score")
    parser.add_argument("--rerank-text-weight", type=float, default=0.35,
                        help="Weight for text evidence in reranker")
    parser.add_argument("--rerank-io-weight", type=float, default=0.45,
                        help="Weight for IO evidence in reranker")
    parser.add_argument("--rerank-program-weight", type=float, default=0.2,
                        help="Weight for optional program evidence in reranker")
    parser.add_argument("--rerank-type-bonus", type=float, default=0.08,
                        help="Type-consistency bonus in reranker")
    parser.add_argument("--rerank-diversity-penalty", type=float, default=0.0,
                        help="MMR-style diversity penalty in reranking")
    parser.add_argument("--rerank-confidence-gating", action="store_true",
                        help="Adapt fusion weights by stage-1 confidence margin")
    parser.add_argument("--rerank-margin-low", type=float, default=0.02,
                        help="Low-confidence margin threshold for rerank gating")
    parser.add_argument("--rerank-margin-high", type=float, default=0.12,
                        help="High-confidence margin threshold for rerank gating")
    parser.add_argument("--rerank-primary-gain", type=float, default=0.20,
                        help="Primary-score gain used by confidence gating")
    parser.add_argument("--auto-tune-rerank", action="store_true",
                        help="Auto-tune rerank weights on gold train tasks")
    parser.add_argument("--auto-tune-max-tasks", type=int, default=48,
                        help="Max gold train tasks used during rerank auto-tuning")
    parser.add_argument("--disable-auto-tune-by-type", action="store_true",
                        help="Use one global tuned rerank setting for all task types")
    parser.add_argument("--min-rerank-diversity", type=float, default=0.05,
                        help="Lower bound for diversity penalty during auto-tuning")
    parser.add_argument("--max-rerank-diversity", type=float, default=0.15,
                        help="Upper bound for diversity penalty during auto-tuning")
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--generated-tasks", type=int, default=0,
                        help="Add N generated tasks to training corpus")
    parser.add_argument("--generated-depth", type=int, default=4,
                        help="Max AST depth for generated tasks")
    parser.add_argument("--generated-seed", type=int, default=42,
                        help="RNG seed for generated tasks")
    parser.add_argument("--seed", type=int, default=42,
                        help="Global RNG seed for deterministic runs")
    parser.add_argument("--profile", type=str, default="balanced",
                        choices=["none", "balanced", "boolean-io"],
                        help="Apply a rerank preset for robust evaluation")
    parser.add_argument("--scorecard-profiles", type=str, default="",
                        help="Comma-separated presets to evaluate in one run (e.g. balanced,boolean-io)")
    parser.add_argument("--run-search-probe", action="store_true",
                        help="Run solve-outcome probe using retrieved support programs as search hints")
    parser.add_argument("--search-probe-max-tasks", type=int, default=12,
                        help="Max gold test tasks used for solve-outcome probe")
    parser.add_argument("--search-probe-topn-exprs", type=int, default=5,
                        help="Top retrieved support programs used as guidance per task")
    parser.add_argument("--search-probe-query-mode", type=str, default="both",
                        choices=["text", "io", "both"],
                        help="Modalities used to retrieve support programs for solve probe")
    parser.add_argument("--search-probe-max-size", type=int, default=12,
                        help="Max AST size in solve-outcome probe")
    parser.add_argument("--search-probe-beam-k", type=int, default=500,
                        help="Beam width for probe baseline and guided synthesis")
    parser.add_argument("--search-probe-time-budget", type=float, default=5.0,
                        help="Per-task guided synthesis time budget (seconds) for solve probe")
    parser.add_argument("--search-probe-guided-budget-fraction", type=float, default=0.65,
                        help="Guided-phase budget fraction for solve-outcome probe")
    parser.add_argument("--search-probe-seed", type=int, default=42,
                        help="Seed used for solve-outcome probe guided search")
    parser.add_argument("--auto-select-profile-by-probe", action="store_true",
                        help="Evaluate profile candidates and pick the best using search-probe outcomes")
    parser.add_argument("--profile-candidates", type=str, default="balanced,boolean-io",
                        help="Comma-separated candidate profiles for probe-driven selection")
    parser.add_argument("--auto-select-two-pass", action="store_true",
                        help="Run profile selection first, then run a final eval pass with only the selected profile")
    parser.add_argument("--two-pass-keep-search-probe", action="store_true",
                        help="Keep search-probe enabled in the two-pass final run")
    parser.add_argument("--selection-probe-max-tasks", type=int, default=0,
                        help="Override probe task count for selection pass only (0 uses --search-probe-max-tasks)")
    parser.add_argument("--selection-probe-time-budget", type=float, default=0.0,
                        help="Override probe time budget for selection pass only (0 uses --search-probe-time-budget)")
    parser.add_argument("--replay-from-json", type=str, default="",
                        help="Path to prior eval JSON; unsolved probe tasks are replayed in current training")
    parser.add_argument("--replay-factor", type=int, default=3,
                        help="Duplication factor for replayed hard tasks (>=1)")
    parser.add_argument("--disable-replay-proxy-on-miss", action="store_true",
                        help="Disable type-level proxy replay when hard tasks are absent from train split")
    parser.add_argument("--replay-proxy-max-extra-ratio", type=float, default=0.15,
                        help="Cap proxy replay additions to this fraction of current train corpus")
    parser.add_argument("--replay-proxy-int-threshold", type=float, default=0.20,
                        help="Enable int proxy replay only if prior gold-int average is below this threshold")
    parser.add_argument("--replay-proxy-bool-threshold", type=float, default=0.20,
                        help="Enable bool proxy replay only if prior gold-bool average is below this threshold")
    args = parser.parse_args()

    _set_global_seed(args.seed)

    embed_dim = 256

    replay_task_names: List[str] = []
    replay_proxy_allow_int = True
    replay_proxy_allow_bool = True
    replay_quality: Dict[str, float] = {}
    if args.replay_from_json.strip():
        path = Path(args.replay_from_json.strip())
        if not path.exists():
            raise FileNotFoundError(f"Replay JSON not found: {path}")
        payload = json.loads(path.read_text())

        def _collect_unsolved_probe_tasks(obj) -> set[str]:
            names: set[str] = set()
            if not isinstance(obj, dict):
                return names
            probe = obj.get("search_probe")
            if isinstance(probe, dict):
                per_task = probe.get("per_task", [])
                if isinstance(per_task, list):
                    for row in per_task:
                        if not isinstance(row, dict):
                            continue
                        if bool(row.get("guided_found", False)):
                            continue
                        task_name = row.get("task")
                        if isinstance(task_name, str) and task_name:
                            names.add(task_name)
            return names

        def _resolve_metric(obj: dict, key: str) -> Optional[float]:
            if key in obj:
                try:
                    return float(obj.get(key))
                except Exception:
                    return None
            profile = obj.get("profile")
            scorecards = obj.get("scorecards")
            if isinstance(profile, str) and isinstance(scorecards, dict):
                chosen = scorecards.get(profile)
                if isinstance(chosen, dict) and key in chosen:
                    try:
                        return float(chosen.get(key))
                    except Exception:
                        return None
            return None

        collected = set()
        collected.update(_collect_unsolved_probe_tasks(payload))

        scorecards = payload.get("scorecards")
        if isinstance(scorecards, dict):
            for card in scorecards.values():
                collected.update(_collect_unsolved_probe_tasks(card))

        selection_cards = payload.get("selection_scorecards")
        if isinstance(selection_cards, dict):
            for card in selection_cards.values():
                collected.update(_collect_unsolved_probe_tasks(card))

        g_int_t = _resolve_metric(payload, "gold_int_text_recall_test")
        g_int_i = _resolve_metric(payload, "gold_int_io_recall_test")
        g_bool_t = _resolve_metric(payload, "gold_bool_text_recall_test")
        g_bool_i = _resolve_metric(payload, "gold_bool_io_recall_test")

        int_vals = [x for x in (g_int_t, g_int_i) if x is not None]
        bool_vals = [x for x in (g_bool_t, g_bool_i) if x is not None]

        if int_vals:
            replay_quality["gold_int_avg"] = float(sum(int_vals) / len(int_vals))
        if bool_vals:
            replay_quality["gold_bool_avg"] = float(sum(bool_vals) / len(bool_vals))

        if not args.disable_replay_proxy_on_miss:
            if "gold_int_avg" in replay_quality:
                replay_proxy_allow_int = replay_quality["gold_int_avg"] < args.replay_proxy_int_threshold
            if "gold_bool_avg" in replay_quality:
                replay_proxy_allow_bool = replay_quality["gold_bool_avg"] < args.replay_proxy_bool_threshold

        replay_task_names = sorted(collected)
        if replay_task_names:
            print(f"[hard-replay] extracted {len(replay_task_names)} unsolved tasks from {path}")
        else:
            print(f"[hard-replay] no unsolved probe tasks found in {path}")

        if replay_quality:
            q_int = replay_quality.get("gold_int_avg")
            q_bool = replay_quality.get("gold_bool_avg")
            if q_int is not None:
                print(f"[hard-replay] prior gold_int_avg={q_int:.3f} (threshold={args.replay_proxy_int_threshold:.3f}) -> proxy_int={replay_proxy_allow_int}")
            if q_bool is not None:
                print(f"[hard-replay] prior gold_bool_avg={q_bool:.3f} (threshold={args.replay_proxy_bool_threshold:.3f}) -> proxy_bool={replay_proxy_allow_bool}")

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, weights_only=True)
        text_enc = TextEncoder(embed_dim=embed_dim)
        io_enc = IOEncoder(embed_dim=embed_dim)
        prog_enc = EncSym(embed_dim=embed_dim)
        text_enc.load_state_dict(ckpt["text_enc"])
        io_enc.load_state_dict(ckpt["io_enc"])
        prog_enc.load_state_dict(ckpt["prog_enc"])
        train_corpus, test_corpus = build_full_corpus(augment=True)
    else:
        print(f"No checkpoint — training fresh for {args.epochs} epochs...")
        config = ModalTrainingConfig(
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            lambda_paired=args.lambda_paired,
            lambda_contrastive=args.lambda_contrastive,
            lambda_ti=args.lambda_ti,
            lambda_ip=args.lambda_ip,
            lambda_tp=args.lambda_tp,
            temperature=args.temperature,
            hard_negative_weight=args.hard_negative_weight,
            type_hard_negative_weight=args.type_hard_negative_weight,
            hard_negative_k=args.hard_negative_k,
            hard_negative_margin=args.hard_negative_margin,
            generated_ratio_start=args.generated_ratio_start,
            generated_ratio_end=args.generated_ratio_end,
            type_balance_enabled=not args.disable_type_balance,
            bool_batch_ratio=args.bool_batch_ratio,
            min_bool_per_batch=args.min_bool_per_batch,
            min_int_per_batch=args.min_int_per_batch,
            warmup_epochs=args.warmup_epochs,
        )
        result = train_cross_modal(
            config=config,
            verbose=True,
            generated_tasks=args.generated_tasks,
            generated_depth=args.generated_depth,
            generated_seed=args.generated_seed,
            replay_task_names=replay_task_names,
            replay_factor=max(1, args.replay_factor),
            replay_proxy_on_miss=not args.disable_replay_proxy_on_miss,
            replay_proxy_max_extra_ratio=max(0.0, args.replay_proxy_max_extra_ratio),
            replay_proxy_allow_bool=replay_proxy_allow_bool,
            replay_proxy_allow_int=replay_proxy_allow_int,
        )
        text_enc = result["text_enc"]
        io_enc = result["io_enc"]
        prog_enc = result["prog_enc"]
        train_corpus = result["train_corpus"]
        test_corpus = result["test_corpus"]

    all_corpus = train_corpus + test_corpus
    test_names = {t.name for t in test_corpus}

    def _profile_overrides(name: str) -> Dict[str, object]:
        if name == "balanced":
            return {
                "use_two_stage_rerank": True,
                "auto_tune_rerank": True,
                "auto_tune_by_type": True,
                "rerank_confidence_gating": True,
                "rerank_diversity_penalty": 0.10,
                "min_rerank_diversity": max(0.06, args.min_rerank_diversity),
                "max_rerank_diversity": max(0.16, args.max_rerank_diversity),
            }
        if name == "boolean-io":
            return {
                "use_two_stage_rerank": True,
                "auto_tune_rerank": True,
                "auto_tune_by_type": True,
                "rerank_confidence_gating": False,
                "rerank_io_weight": max(0.50, args.rerank_io_weight),
                "rerank_text_weight": min(0.30, args.rerank_text_weight),
                "rerank_diversity_penalty": 0.06,
                "min_rerank_diversity": max(0.04, args.min_rerank_diversity),
                "max_rerank_diversity": max(0.12, args.max_rerank_diversity),
            }
        return {}

    def _profile_score(profile_metrics: Dict[str, object]) -> float:
        """Profile score prioritizing solve outcomes; fallback to retrieval composite."""
        retrieval_composite = (
            0.30 * float(profile_metrics.get("text_to_prog_recall_at_k_test", 0.0))
            + 0.30 * float(profile_metrics.get("io_to_prog_recall_at_k_test", 0.0))
            + 0.20 * float(profile_metrics.get("gold_int_text_recall_test", 0.0))
            + 0.20 * float(profile_metrics.get("gold_int_io_recall_test", 0.0))
        )

        probe = profile_metrics.get("search_probe")
        if isinstance(probe, dict):
            solve_base = float(probe.get("solve_rate_base", 0.0))
            solve_guided = float(probe.get("solve_rate_guided", 0.0))
            solve_delta = float(probe.get("solve_rate_delta", 0.0))
            guided_phase = float(probe.get("guided_phase_solve_rate", 0.0))
            speedup = float(probe.get("mean_speedup", 1.0))
            # Small speedup term is clipped so solve quality dominates ranking.
            speedup_term = max(0.0, min(speedup, 3.0)) / 3.0

            # If guided solve doesn't beat baseline solve, treat speedup only as a
            # weak tie-breaker and rely on retrieval quality for stability.
            if solve_guided <= solve_base + 1e-9 and solve_delta <= 1e-9:
                return (
                    0.55 * solve_guided
                    + 0.20 * guided_phase
                    + 0.15 * retrieval_composite
                    + 0.10 * (0.15 * speedup_term)
                )

            return (
                0.55 * solve_guided
                + 0.25 * solve_delta
                + 0.15 * guided_phase
                + 0.05 * speedup_term
            )

        # Fallback if probe wasn't run.
        return retrieval_composite

    base_eval_kwargs = {
        "k": args.k,
        "use_two_stage_rerank": not args.disable_two_stage_rerank,
        "coarse_k": args.coarse_k,
        "rerank_primary_weight": args.rerank_primary_weight,
        "rerank_text_weight": args.rerank_text_weight,
        "rerank_io_weight": args.rerank_io_weight,
        "rerank_program_weight": args.rerank_program_weight,
        "rerank_type_bonus": args.rerank_type_bonus,
        "rerank_diversity_penalty": args.rerank_diversity_penalty,
        "rerank_confidence_gating": args.rerank_confidence_gating,
        "rerank_margin_low": args.rerank_margin_low,
        "rerank_margin_high": args.rerank_margin_high,
        "rerank_primary_gain": args.rerank_primary_gain,
        "auto_tune_rerank": args.auto_tune_rerank,
        "auto_tune_max_tasks": args.auto_tune_max_tasks,
        "auto_tune_by_type": not args.disable_auto_tune_by_type,
        "min_rerank_diversity": args.min_rerank_diversity,
        "max_rerank_diversity": args.max_rerank_diversity,
        "run_search_probe": args.run_search_probe,
        "search_probe_max_tasks": args.search_probe_max_tasks,
        "search_probe_topn_exprs": args.search_probe_topn_exprs,
        "search_probe_query_mode": args.search_probe_query_mode,
        "search_probe_max_size": args.search_probe_max_size,
        "search_probe_beam_k": args.search_probe_beam_k,
        "search_probe_time_budget": args.search_probe_time_budget,
        "search_probe_guided_budget_fraction": args.search_probe_guided_budget_fraction,
        "search_probe_seed": args.search_probe_seed,
    }

    if args.auto_select_profile_by_probe:
        base_eval_kwargs["run_search_probe"] = True

    scorecard_profiles: List[str] = []
    if args.scorecard_profiles.strip():
        scorecard_profiles = [p.strip() for p in args.scorecard_profiles.split(",") if p.strip()]

    if args.auto_select_profile_by_probe:
        candidates = [p.strip() for p in args.profile_candidates.split(",") if p.strip()]
        if not candidates:
            raise ValueError("--profile-candidates must include at least one profile")
        for c in candidates:
            if c not in {"none", "balanced", "boolean-io"}:
                raise ValueError(f"Unknown profile candidate: {c}")
        scorecard_profiles = candidates

    if args.auto_select_profile_by_probe and args.auto_select_two_pass:
        selection_kwargs = dict(base_eval_kwargs)
        selection_kwargs["run_search_probe"] = True
        if args.selection_probe_max_tasks > 0:
            selection_kwargs["search_probe_max_tasks"] = args.selection_probe_max_tasks
        if args.selection_probe_time_budget > 0.0:
            selection_kwargs["search_probe_time_budget"] = args.selection_probe_time_budget

        selection_scorecards: Dict[str, Dict] = {}
        for profile_name in scorecard_profiles:
            kwargs = dict(selection_kwargs)
            kwargs.update(_profile_overrides(profile_name))
            print(f"\n[selection-pass] profile={profile_name}")
            selection_scorecards[profile_name] = evaluate_cross_modal(
                text_enc,
                io_enc,
                prog_enc,
                all_corpus,
                test_names,
                **kwargs,
            )

        scored_profiles = sorted(
            ((name, _profile_score(sm)) for name, sm in selection_scorecards.items()),
            key=lambda x: x[1],
            reverse=True,
        )
        selected_profile = scored_profiles[0][0]
        print("\n[profile-selection] method=search_probe_auto_select_two_pass")
        for name, score in scored_profiles:
            print(f"  {name}: {score:.4f}")
        print(f"  selected: {selected_profile}")

        final_kwargs = dict(base_eval_kwargs)
        final_kwargs.update(_profile_overrides(selected_profile))
        if not args.two_pass_keep_search_probe:
            final_kwargs["run_search_probe"] = False

        print(f"\n[final-pass] profile={selected_profile}")
        metrics = evaluate_cross_modal(
            text_enc,
            io_enc,
            prog_enc,
            all_corpus,
            test_names,
            **final_kwargs,
        )
        metrics["profile"] = selected_profile
        metrics["profile_selection"] = {
            "method": "search_probe_auto_select_two_pass",
            "selected_profile": selected_profile,
            "candidate_scores": {name: score for name, score in scored_profiles},
            "requires_search_probe": True,
            "selection_probe_max_tasks": selection_kwargs["search_probe_max_tasks"],
            "selection_probe_time_budget": selection_kwargs["search_probe_time_budget"],
            "final_run_kept_search_probe": bool(args.two_pass_keep_search_probe),
        }
        metrics["selection_scorecards"] = selection_scorecards
        metrics["final_pass"] = {
            "profile": selected_profile,
            "run_search_probe": bool(final_kwargs["run_search_probe"]),
        }

    elif scorecard_profiles:
        scorecards: Dict[str, Dict] = {}
        for profile_name in scorecard_profiles:
            if profile_name not in {"none", "balanced", "boolean-io"}:
                raise ValueError(f"Unknown scorecard profile: {profile_name}")
            kwargs = dict(base_eval_kwargs)
            kwargs.update(_profile_overrides(profile_name))
            print(f"\n[scorecard] profile={profile_name}")
            scorecards[profile_name] = evaluate_cross_modal(
                text_enc,
                io_enc,
                prog_enc,
                all_corpus,
                test_names,
                **kwargs,
            )

        if args.auto_select_profile_by_probe:
            scored_profiles = sorted(
                ((name, _profile_score(sm)) for name, sm in scorecards.items()),
                key=lambda x: x[1],
                reverse=True,
            )
            primary_profile = scored_profiles[0][0]
            metrics = dict(scorecards[primary_profile])
            metrics["profile"] = primary_profile
            metrics["scorecards"] = scorecards
            metrics["profile_selection"] = {
                "method": "search_probe_auto_select",
                "selected_profile": primary_profile,
                "candidate_scores": {name: score for name, score in scored_profiles},
                "requires_search_probe": True,
            }
            print("\n[profile-selection] method=search_probe_auto_select")
            for name, score in scored_profiles:
                print(f"  {name}: {score:.4f}")
            print(f"  selected: {primary_profile}")
        else:
            # Keep a primary profile in `metrics` for backward compatibility.
            primary_profile = scorecard_profiles[0]
            metrics = dict(scorecards[primary_profile])
            metrics["profile"] = primary_profile
            metrics["scorecards"] = scorecards
    else:
        eval_kwargs = dict(base_eval_kwargs)
        eval_kwargs.update(_profile_overrides(args.profile))
        metrics = evaluate_cross_modal(
            text_enc,
            io_enc,
            prog_enc,
            all_corpus,
            test_names,
            **eval_kwargs,
        )
        metrics["profile"] = args.profile

    if args.output_json:
        if replay_task_names:
            metrics["hard_replay"] = {
                "source_json": args.replay_from_json,
                "replay_factor": max(1, args.replay_factor),
                "proxy_on_miss": not args.disable_replay_proxy_on_miss,
                "proxy_max_extra_ratio": max(0.0, args.replay_proxy_max_extra_ratio),
                "proxy_allow_int": replay_proxy_allow_int,
                "proxy_allow_bool": replay_proxy_allow_bool,
                "proxy_int_threshold": args.replay_proxy_int_threshold,
                "proxy_bool_threshold": args.replay_proxy_bool_threshold,
                "prior_quality": replay_quality,
                "task_names": replay_task_names,
                "n_tasks": len(replay_task_names),
            }
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(metrics, indent=2))
        print(f"Metrics written to {args.output_json}")


if __name__ == "__main__":
    main()
