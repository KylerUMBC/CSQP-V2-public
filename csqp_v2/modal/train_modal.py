"""
train_modal.py
--------------
Training script for cross-modal alignment encoders.

Usage::

    python -m csqp_v2.modal.train_modal [--epochs 50] [--lr 1e-3] [--include-bool]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .text_encoder import TextEncoder
from .io_encoder import IOEncoder
from ..bridge.enc_sym import EncSym
from .modal_trainer import ModalTrainer, ModalTrainingConfig, AnnotatedTask
from .gold_solutions import build_full_corpus, build_int_corpus, build_bool_corpus
from .task_generator import generate_int_tasks
from ..tasks.bool_tasks import BOOL_TASKS
from ..bridge.comp_loss import CompositionOperator


def train_cross_modal(
    config: Optional[ModalTrainingConfig] = None,
    include_bool: bool = True,
    augment: bool = True,
    save_path: Optional[Path] = None,
    verbose: bool = True,
    generated_tasks: int = 0,
    generated_depth: int = 4,
    generated_seed: int = 42,
    replay_task_names: Optional[Sequence[str]] = None,
    replay_factor: int = 2,
    replay_proxy_on_miss: bool = True,
    replay_proxy_max_extra_ratio: float = 0.15,
    replay_proxy_allow_bool: bool = True,
    replay_proxy_allow_int: bool = True,
    comp_pairs: Optional[List[Tuple[str, str, str]]] = None,
    lambda_comp: float = 0.3,
    extra_gold_n: int = 0,
    extra_gold_depth: int = 3,
    extra_gold_seed: int = 99,
) -> Dict:
    """Train cross-modal encoders on gold-labeled task data.

    Args:
        generated_tasks: If > 0, add this many programmatically-generated
            tasks to the training corpus via ``generate_int_tasks``.
            These require no manual annotation and scale the corpus
            from ~28 to hundreds of examples.
        generated_depth: Maximum AST depth for generated tasks (default 4).
        generated_seed: RNG seed for the task generator.

    Returns:
        Dict with keys: losses, epochs, elapsed_s, n_train, n_test,
        and the trained encoder objects.
    """
    config = config or ModalTrainingConfig()

    # Build gold corpus
    if include_bool:
        train_corpus, test_corpus = build_full_corpus(
            augment=augment,
            extra_gold_n=extra_gold_n,
            extra_gold_depth=extra_gold_depth,
            extra_gold_seed=extra_gold_seed,
        )
    else:
        train_corpus, test_corpus = build_int_corpus(augment=augment)

    # Add programmatically generated tasks to training only
    if generated_tasks > 0:
        if verbose:
            print(f"Generating {generated_tasks} tasks (depth≤{generated_depth})...")
        gen = generate_int_tasks(
            n=generated_tasks,
            max_depth=generated_depth,
            seed=generated_seed,
        )
        if verbose:
            print(f"  Generated {len(gen)} unique tasks.")
        train_corpus = train_corpus + gen

    # Replay hard tasks by duplicating selected task-name groups.
    # This increases how often those tasks are sampled as representatives.
    replayed_names: List[str] = []
    replay_proxy: Dict[str, int] = {"bool": 0, "int": 0}
    proxy_cap = 0
    if replay_task_names:
        replay_set = {n for n in replay_task_names if n}
        if replay_set and replay_factor > 1:
            hard_entries = [t for t in train_corpus if t.name in replay_set]
            if hard_entries:
                train_corpus = train_corpus + hard_entries * (replay_factor - 1)
                replayed_names = sorted({t.name for t in hard_entries})

            if replay_proxy_on_miss:
                matched = set(replayed_names)
                missing = sorted(replay_set - matched)
                if missing:
                    bool_names = set(BOOL_TASKS.keys())
                    need_bool = any(n in bool_names for n in missing) and replay_proxy_allow_bool
                    need_int = any(n not in bool_names for n in missing) and replay_proxy_allow_int

                    ref_corpus = list(train_corpus)
                    proxy_cap = max(0, int(round(len(ref_corpus) * max(0.0, replay_proxy_max_extra_ratio))))
                    proxy_remaining = proxy_cap

                    if proxy_remaining > 0 and need_bool:
                        bool_entries = [t for t in ref_corpus if t.name in bool_names]
                        if bool_entries:
                            take_n = max(0, min(proxy_remaining, len(bool_entries)))
                            proxy_take = bool_entries[:take_n]
                            train_corpus = train_corpus + proxy_take
                            replay_proxy["bool"] = len(proxy_take)
                            proxy_remaining -= len(proxy_take)

                    if proxy_remaining > 0 and need_int:
                        int_entries = [t for t in ref_corpus if t.name not in bool_names and not t.name.startswith("gen_")]
                        if int_entries:
                            take_n = max(0, min(proxy_remaining, len(int_entries)))
                            proxy_take = int_entries[:take_n]
                            train_corpus = train_corpus + proxy_take
                            replay_proxy["int"] = len(proxy_take)
                            proxy_remaining -= len(proxy_take)

    if verbose:
        print(f"Training corpus: {len(train_corpus)} samples")
        print(f"Test corpus:     {len(test_corpus)} samples")
        if replayed_names:
            print(f"Hard-task replay: {len(replayed_names)} tasks, factor={replay_factor}")
        if replay_proxy["bool"] > 0 or replay_proxy["int"] > 0:
            print("Hard-task proxy replay:")
            print(f"  proxy cap (max extra): {proxy_cap} entries")
            if replay_proxy["bool"] > 0:
                print(f"  bool proxy entries added: {replay_proxy['bool']}")
            if replay_proxy["int"] > 0:
                print(f"  int proxy entries added:  {replay_proxy['int']}")
        print(f"Config: epochs={config.epochs}, lr={config.lr}, "
              f"batch_size={config.batch_size}")
        print()

    # Instantiate encoders
    embed_dim = 256
    text_enc = TextEncoder(embed_dim=embed_dim)
    io_enc = IOEncoder(embed_dim=embed_dim)
    prog_enc = EncSym(embed_dim=embed_dim)

    config.lambda_comp = lambda_comp
    comp_op = CompositionOperator(embed_dim=embed_dim) if comp_pairs else None
    trainer = ModalTrainer(text_enc, io_enc, prog_enc, config, comp_pairs=comp_pairs, comp_op=comp_op)

    t0 = time.time()
    result = trainer.train(train_corpus)
    elapsed = time.time() - t0

    if verbose:
        print(f"{'Epoch':>7}  {'Loss':>10}")
        print(f"{'-'*7}  {'-'*10}")
        for i, loss in enumerate(result.losses, 1):
            print(f"{i:>5}/{config.epochs}  {loss:>10.4f}")
        print()
        print(f"Training complete: {result.epochs_trained} epochs in {elapsed:.1f}s")

    # Save checkpoint
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "text_enc": text_enc.state_dict(),
            "io_enc": io_enc.state_dict(),
            "prog_enc": prog_enc.state_dict(),
            "config": {
                "epochs": config.epochs,
                "lr": config.lr,
                "batch_size": config.batch_size,
                "lambda_paired": config.lambda_paired,
                "lambda_contrastive": config.lambda_contrastive,
                "lambda_ti": config.lambda_ti,
                "lambda_ip": config.lambda_ip,
                "lambda_tp": config.lambda_tp,
                "temperature": config.temperature,
                "hard_negative_weight": config.hard_negative_weight,
                "type_hard_negative_weight": config.type_hard_negative_weight,
                "hard_negative_k": config.hard_negative_k,
                "hard_negative_margin": config.hard_negative_margin,
                "generated_ratio_start": config.generated_ratio_start,
                "generated_ratio_end": config.generated_ratio_end,
                "type_balance_enabled": config.type_balance_enabled,
                "bool_batch_ratio": config.bool_batch_ratio,
                "min_bool_per_batch": config.min_bool_per_batch,
                "min_int_per_batch": config.min_int_per_batch,
            },
            "comp_op": comp_op.state_dict() if comp_op is not None else None,
            "lambda_comp": config.lambda_comp,
            "proj_text": trainer.aligner.proj_text.state_dict() if trainer.aligner.proj_text is not None else None,
            "proj_io":   trainer.aligner.proj_io.state_dict()   if trainer.aligner.proj_io   is not None else None,
            "proj_prog": trainer.aligner.proj_prog.state_dict() if trainer.aligner.proj_prog is not None else None,
        }, save_path)
        if verbose:
            print(f"Checkpoint saved to {save_path}")

    return {
        "losses": result.losses,
        "epochs": result.epochs_trained,
        "elapsed_s": elapsed,
        "n_train": len(train_corpus),
        "n_test": len(test_corpus),
        "replayed_tasks": replayed_names,
        "replay_factor": replay_factor,
        "replay_proxy": replay_proxy,
        "replay_proxy_max_extra_ratio": replay_proxy_max_extra_ratio,
        "replay_proxy_allow_bool": replay_proxy_allow_bool,
        "replay_proxy_allow_int": replay_proxy_allow_int,
        "text_enc": text_enc,
        "io_enc": io_enc,
        "prog_enc": prog_enc,
        "train_corpus": train_corpus,
        "test_corpus": test_corpus,
        "comp_op": comp_op,
        "comp_pairs": comp_pairs or [],
        "aligner": trainer.aligner,
    }


def main():
    parser = argparse.ArgumentParser(description="Train cross-modal alignment")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=16)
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
    parser.add_argument("--no-bool", action="store_true",
                        help="Exclude boolean tasks")
    parser.add_argument("--no-augment", action="store_true",
                        help="Disable description augmentation")
    parser.add_argument("--save", type=str, default=None,
                        help="Path to save model checkpoint")
    parser.add_argument("--output-json", type=str, default=None,
                        help="Path to write loss curve JSON")
    parser.add_argument("--generated-tasks", type=int, default=0,
                        help="Add N programmatically-generated tasks to training")
    parser.add_argument("--generated-depth", type=int, default=4,
                        help="Max AST depth for generated tasks (default 4)")
    parser.add_argument("--generated-seed", type=int, default=42,
                        help="RNG seed for task generator")
    parser.add_argument("--lambda-comp", type=float, default=0.3,
                        help="Weight for compositional consistency loss")
    args = parser.parse_args()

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

    results = train_cross_modal(
        config=config,
        include_bool=not args.no_bool,
        augment=not args.no_augment,
        save_path=Path(args.save) if args.save else None,
        generated_tasks=args.generated_tasks,
        generated_depth=args.generated_depth,
        generated_seed=args.generated_seed,
        comp_pairs=None,
        lambda_comp=args.lambda_comp,
    )

    if args.output_json:
        out = {
            "losses": results["losses"],
            "epochs": results["epochs"],
            "elapsed_s": results["elapsed_s"],
            "n_train": results["n_train"],
            "n_test": results["n_test"],
        }
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(out, indent=2))
        print(f"Loss curve written to {args.output_json}")


if __name__ == "__main__":
    main()
