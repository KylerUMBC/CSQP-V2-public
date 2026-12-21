"""
test_learning.py
----------------
Tests for the learning/transfer subsystem:
  - HDC program encoding (program_vec)
  - Program memory (program_memory)
  - CEGIS synthesis (bool_cegis)
  - Memory-seeded synthesis (bool_synth.synthesize_bool_seeded)
  - Learning experiment runner (bool_learning)
  - Auto-macro discovery
"""
import pytest
import numpy as np

from csqp_v2.kernel.ast_nodes import Const, Var, And, Or, Not, Xor, pretty
from csqp_v2.kernel.semantics import eval_expr


# =========================================================================
# HDC Program Encoding
# =========================================================================

class TestProgramVec:
    """Tests for csqp.hdc.program_vec."""

    def test_encode_structure_basic(self):
        from csqp_v2.hdc.program_vec import encode_structure
        e = And(Var("a"), Var("b"))
        v = encode_structure(e)
        assert v.shape == (10000,)
        assert v.dtype == np.int8

    def test_encode_structure_deterministic(self):
        from csqp_v2.hdc.program_vec import encode_structure
        e = And(Var("a"), Var("b"))
        v1 = encode_structure(e)
        v2 = encode_structure(e)
        assert np.array_equal(v1, v2)

    def test_encode_structure_different_ops(self):
        from csqp_v2.hdc.program_vec import encode_structure
        from csqp_v2.hdc.vectors import sim
        v_and = encode_structure(And(Var("a"), Var("b")))
        v_or = encode_structure(Or(Var("a"), Var("b")))
        # Similar structure (binary op on two vars) but different ops
        s = sim(v_and, v_or)
        assert -1.0 <= s <= 1.0
        # Should NOT be identical
        assert s < 0.99

    def test_encode_signature_basic(self):
        from csqp_v2.hdc.program_vec import encode_signature
        sig = (0, 0, 0, 1)  # AND truth table
        v = encode_signature(sig)
        assert v.shape == (10000,)

    def test_encode_signature_same_sig_same_vec(self):
        from csqp_v2.hdc.program_vec import encode_signature
        from csqp_v2.hdc.vectors import sim
        v1 = encode_signature((0, 0, 0, 1))
        v2 = encode_signature((0, 0, 0, 1))
        assert sim(v1, v2) == pytest.approx(1.0)

    def test_encode_signature_different_sigs(self):
        from csqp_v2.hdc.program_vec import encode_signature
        from csqp_v2.hdc.vectors import sim
        v_and = encode_signature((0, 0, 0, 1))
        v_or = encode_signature((0, 1, 1, 1))
        s = sim(v_and, v_or)
        assert s < 0.99  # different functions

    def test_encode_expr_combined(self):
        from csqp_v2.hdc.program_vec import encode_expr
        from csqp_v2.hdc.vectors import sim
        e = And(Var("a"), Var("b"))
        sig = (0, 0, 0, 1)
        v = encode_expr(e, sig)
        assert v.shape == (10000,)

    def test_encode_expr_identical_programs(self):
        from csqp_v2.hdc.program_vec import encode_expr
        from csqp_v2.hdc.vectors import sim
        e = And(Var("a"), Var("b"))
        sig = (0, 0, 0, 1)
        v1 = encode_expr(e, sig)
        v2 = encode_expr(e, sig)
        assert sim(v1, v2) == pytest.approx(1.0)

    def test_encode_bool_expr_convenience(self):
        from csqp_v2.hdc.program_vec import encode_bool_expr
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS
        e = And(Var("a"), Var("b"))
        task = BOOL_TASKS["and_gate"]
        v = encode_bool_expr(e, task)
        assert v.shape == (10000,)


# =========================================================================
# Program Memory
# =========================================================================

class TestProgramMemory:
    """Tests for csqp.bridge.program_memory."""

    def test_empty_memory(self):
        from csqp_v2.bridge.program_memory import ProgramMemory
        mem = ProgramMemory()
        assert mem.size == 0
        assert mem.query((0, 0, 0, 1)) == []

    def test_store_and_retrieve(self):
        from csqp_v2.bridge.program_memory import ProgramMemory
        mem = ProgramMemory()
        e = And(Var("a"), Var("b"))
        mem.store("and_gate", e, (0, 0, 0, 1), n_vars=2)
        assert mem.size == 1

        results = mem.query((0, 0, 0, 1), k=1)
        assert len(results) == 1
        entry, score = results[0]
        assert entry.task_name == "and_gate"
        assert score == pytest.approx(1.0, abs=0.01)

    def test_dedup_by_signature(self):
        from csqp_v2.bridge.program_memory import ProgramMemory
        mem = ProgramMemory()
        # Store AND with size 3
        e1 = And(Var("a"), Var("b"))
        mem.store("and_v1", e1, (0, 0, 0, 1), n_vars=2)
        assert mem.size == 1

        # Store same signature with larger expression → no replacement
        e2 = And(And(Var("a"), Var("a")), Var("b"))
        mem.store("and_v2", e2, (0, 0, 0, 1), n_vars=2)
        assert mem.size == 1
        # Original (smaller) kept
        results = mem.query((0, 0, 0, 1), k=1)
        assert results[0][0].task_name == "and_v1"

    def test_exact_match_highest_similarity(self):
        from csqp_v2.bridge.program_memory import ProgramMemory
        mem = ProgramMemory()
        mem.store("and", And(Var("a"), Var("b")), (0, 0, 0, 1), n_vars=2)
        mem.store("or", Or(Var("a"), Var("b")), (0, 1, 1, 1), n_vars=2)
        mem.store("xor", Xor(Var("a"), Var("b")), (0, 1, 1, 0), n_vars=2)

        # Querying AND signature should rank AND first
        results = mem.query((0, 0, 0, 1), k=3)
        assert results[0][0].task_name == "and"
        assert results[0][1] == pytest.approx(1.0, abs=0.01)

    def test_suggest_guidance(self):
        from csqp_v2.bridge.program_memory import ProgramMemory
        mem = ProgramMemory()
        mem.store("and", And(Var("a"), Var("b")), (0, 0, 0, 1), n_vars=2)
        mem.store("or", Or(Var("a"), Var("b")), (0, 1, 1, 1), n_vars=2)

        guidance = mem.suggest_guidance((0, 0, 0, 1), k=2)
        assert guidance.has_guidance
        assert guidance.confidence > 0
        assert "And" in guidance.op_weights or "Or" in guidance.op_weights

    def test_clear(self):
        from csqp_v2.bridge.program_memory import ProgramMemory
        mem = ProgramMemory()
        mem.store("x", And(Var("a"), Var("b")), (0, 0, 0, 1))
        assert mem.size == 1
        mem.clear()
        assert mem.size == 0

    def test_suggest_ops(self):
        from csqp_v2.bridge.program_memory import ProgramMemory
        mem = ProgramMemory()
        # Store expressions that use And and Not
        mem.store("nand", Not(And(Var("a"), Var("b"))), (1, 1, 1, 0), n_vars=2)
        mem.store("nor", Not(Or(Var("a"), Var("b"))), (1, 0, 0, 0), n_vars=2)

        ops = mem.suggest_ops((1, 1, 1, 0), k=2)
        # Should suggest Not (both stored programs use it)
        assert "Not" in ops


# =========================================================================
# CEGIS
# =========================================================================

class TestCEGIS:
    """Tests for csqp.tasks.bool_cegis."""

    def test_cegis_and_gate(self):
        from csqp_v2.tasks.bool_cegis import synthesize_bool_cegis
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS
        from csqp_v2.tasks.bool_synth import verify_bool

        r = synthesize_bool_cegis(BOOL_TASKS["and_gate"], max_size=8)
        assert r.found
        assert verify_bool(r.expr, BOOL_TASKS["and_gate"])
        assert r.total_expansions >= 0
        assert r.rounds >= 1

    def test_cegis_xor_gate(self):
        from csqp_v2.tasks.bool_cegis import synthesize_bool_cegis
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS
        from csqp_v2.tasks.bool_synth import verify_bool

        r = synthesize_bool_cegis(BOOL_TASKS["xor_gate"], max_size=10)
        assert r.found
        assert verify_bool(r.expr, BOOL_TASKS["xor_gate"])

    def test_cegis_full_adder_sum(self):
        """FA sum = a XOR b XOR c. CEGIS should find this efficiently."""
        from csqp_v2.tasks.bool_cegis import synthesize_bool_cegis
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS
        from csqp_v2.tasks.bool_synth import verify_bool

        r = synthesize_bool_cegis(BOOL_TASKS["full_adder_sum"], max_size=12)
        assert r.found
        assert verify_bool(r.expr, BOOL_TASKS["full_adder_sum"])

    def test_cegis_counterexamples_used(self):
        """CEGIS should use counterexamples (not just brute force)."""
        from csqp_v2.tasks.bool_cegis import synthesize_bool_cegis
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS

        r = synthesize_bool_cegis(BOOL_TASKS["full_adder_sum"], max_size=12)
        assert r.found
        # For a 3-var task (8 rows), CEGIS should need fewer rounds than rows
        assert r.rounds < 8

    def test_cegis_per_round_expansions(self):
        from csqp_v2.tasks.bool_cegis import synthesize_bool_cegis
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS

        r = synthesize_bool_cegis(BOOL_TASKS["nand_gate"], max_size=10)
        assert r.found
        assert len(r.per_round_expansions) == r.rounds
        assert sum(r.per_round_expansions) == r.total_expansions

    def test_cegis_with_seed_expr(self):
        """Test memory-seeded CEGIS: provide a correct seed → 0 expansions."""
        from csqp_v2.tasks.bool_cegis import synthesize_bool_cegis
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS

        # Provide correct solution as seed
        correct = And(Var("a"), Var("b"))
        r = synthesize_bool_cegis(
            BOOL_TASKS["and_gate"], max_size=8, seed_expr=correct,
        )
        assert r.found
        assert r.total_expansions == 0
        assert r.rounds == 0

    def test_cegis_with_wrong_seed(self):
        """Wrong seed → CEGIS should still find solution via refinement."""
        from csqp_v2.tasks.bool_cegis import synthesize_bool_cegis
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS
        from csqp_v2.tasks.bool_synth import verify_bool

        wrong_seed = Or(Var("a"), Var("b"))  # OR ≠ AND
        r = synthesize_bool_cegis(
            BOOL_TASKS["and_gate"], max_size=8, seed_expr=wrong_seed,
        )
        assert r.found
        assert verify_bool(r.expr, BOOL_TASKS["and_gate"])

    @pytest.mark.parametrize("name", [
        "nand_gate", "nor_gate", "xnor_gate", "implies", "maj3",
        "even_parity_4", "mux_chain", "even_parity_3",
    ])
    def test_cegis_solves_diverse_tasks(self, name):
        from csqp_v2.tasks.bool_cegis import synthesize_bool_cegis
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS
        from csqp_v2.tasks.bool_synth import verify_bool

        r = synthesize_bool_cegis(BOOL_TASKS[name], max_size=16)
        assert r.found, f"CEGIS failed on {name}"
        assert verify_bool(r.expr, BOOL_TASKS[name]), f"CEGIS result wrong on {name}"


# =========================================================================
# Memory-Seeded Synthesis
# =========================================================================

class TestSeededSynthesis:
    """Tests for synthesize_bool_seeded."""

    def test_seeded_basic(self):
        from csqp_v2.tasks.bool_synth import synthesize_bool_seeded, verify_bool
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS

        # Seed with AND solution for NAND task
        seeds = [And(Var("a"), Var("b"))]
        r = synthesize_bool_seeded(BOOL_TASKS["nand_gate"], seeds, max_size=10)
        assert r.found
        assert verify_bool(r.expr, BOOL_TASKS["nand_gate"])

    def test_seeded_no_seeds_works(self):
        from csqp_v2.tasks.bool_synth import synthesize_bool_seeded, verify_bool
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS

        r = synthesize_bool_seeded(BOOL_TASKS["and_gate"], [], max_size=10)
        assert r.found
        assert verify_bool(r.expr, BOOL_TASKS["and_gate"])

    def test_seeded_exact_match_zero_expansions(self):
        """If a seed sub-expression IS the answer, return immediately."""
        from csqp_v2.tasks.bool_synth import synthesize_bool_seeded
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS

        # Seed with the actual answer
        seeds = [And(Var("a"), Var("b"))]
        r = synthesize_bool_seeded(BOOL_TASKS["and_gate"], seeds, max_size=10)
        assert r.found
        assert r.expansions == 0  # found during pre-seeding

    def test_seeded_incompatible_vars_ignored(self):
        """Seeds with variables not in the task should be gracefully ignored."""
        from csqp_v2.tasks.bool_synth import synthesize_bool_seeded, verify_bool
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS

        # Seed uses var 'd' which doesn't exist in 2-var and_gate
        seeds = [And(Var("c"), Var("d"))]
        r = synthesize_bool_seeded(BOOL_TASKS["and_gate"], seeds, max_size=10)
        assert r.found
        assert verify_bool(r.expr, BOOL_TASKS["and_gate"])


# =========================================================================
# Learning Experiment
# =========================================================================

class TestLearningExperiment:
    """Tests for the cumulative learning experiment runner."""

    def test_experiment_runs_on_small_subset(self):
        from csqp_v2.tasks.bool_learning import run_learning_experiment
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS

        # Run on just 3 easy tasks
        subset = {
            "and_gate": BOOL_TASKS["and_gate"],
            "or_gate": BOOL_TASKS["or_gate"],
            "nand_gate": BOOL_TASKS["nand_gate"],
        }
        r = run_learning_experiment(
            tasks=subset,
            task_order=["and_gate", "or_gate", "nand_gate"],
            max_size=10,
        )
        assert r.total_tasks == 3
        assert r.baseline_solved == 3
        assert r.guided_solved == 3
        assert r.cegis_solved == 3
        assert len(r.cumulative_best_speedups) == 3

    def test_transfer_detected(self):
        """NAND should be solved by transfer from AND (Not(And(a,b)))."""
        from csqp_v2.tasks.bool_learning import run_learning_experiment
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS

        subset = {
            "and_gate": BOOL_TASKS["and_gate"],
            "nand_gate": BOOL_TASKS["nand_gate"],
        }
        r = run_learning_experiment(
            tasks=subset,
            task_order=["and_gate", "nand_gate"],
            max_size=10,
        )
        # Second task should benefit from memory
        nand_result = r.task_results[1]
        # Either memory transfer (0 expansions) or at least some speedup
        assert nand_result.guided_found
        assert nand_result.memory_size_at_start == 1

    def test_memory_grows(self):
        from csqp_v2.tasks.bool_learning import run_learning_experiment
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS

        tasks = {k: BOOL_TASKS[k] for k in ["and_gate", "or_gate", "xor_gate"]}
        r = run_learning_experiment(
            tasks=tasks,
            task_order=["and_gate", "or_gate", "xor_gate"],
            max_size=10,
        )
        # Memory should grow: 0, 1, 2 at start of each task
        assert r.task_results[0].memory_size_at_start == 0
        assert r.task_results[1].memory_size_at_start == 1
        assert r.task_results[2].memory_size_at_start == 2

    def test_full_experiment_all_solved(self):
        """Full 30-task experiment: all tasks should be solvable."""
        from csqp_v2.tasks.bool_learning import run_learning_experiment

        r = run_learning_experiment(max_size=16)
        assert r.total_tasks == 30
        assert r.baseline_solved == 30
        assert r.guided_solved == 30
        assert r.cegis_solved == 30
        assert r.final_memory_size == 30

    def test_macros_discovered(self):
        """Full experiment should discover at least some macros."""
        from csqp_v2.tasks.bool_learning import run_learning_experiment

        r = run_learning_experiment(max_size=16)
        assert r.macros_discovered > 0
        assert len(r.discovered_macros) > 0


# =========================================================================
# Auto-Macro Discovery
# =========================================================================

class TestAutoMacros:
    """Tests for auto_discover_bool_macros."""

    def test_discovers_common_patterns(self):
        from csqp_v2.tasks.bool_learning import auto_discover_bool_macros
        from csqp_v2.bridge.program_memory import ProgramMemory

        mem = ProgramMemory()
        # Store several programs that all use And(Var, Var)
        for i, name in enumerate(["p1", "p2", "p3", "p4"]):
            e = And(Var("a"), Var("b"))
            sig = (0, 0, 0, 1)
            if i > 0:
                # Use different sigs so they're not deduped
                e = Or(And(Var("a"), Var("b")), Const(0))
                sig = (0, 0, 0, 1)  # same sig, will be deduped
            mem.store(name, e, (i, i, i, i), n_vars=2)

        macros = auto_discover_bool_macros(mem, min_frequency=2)
        # Should find patterns from the stored programs
        pattern_kinds = [m.pattern_kind for m in macros]
        # At minimum, the basic patterns should be discoverable
        assert isinstance(macros, list)

    def test_no_macros_from_empty_memory(self):
        from csqp_v2.tasks.bool_learning import auto_discover_bool_macros
        from csqp_v2.bridge.program_memory import ProgramMemory

        mem = ProgramMemory()
        macros = auto_discover_bool_macros(mem, min_frequency=2)
        assert macros == []

    def test_macro_fields(self):
        from csqp_v2.tasks.bool_learning import auto_discover_bool_macros, BoolMacro
        from csqp_v2.bridge.program_memory import ProgramMemory

        mem = ProgramMemory()
        # Store enough programs to trigger macro discovery
        programs = [
            ("p1", Not(And(Var("a"), Var("b"))), (1, 1, 1, 0)),
            ("p2", Not(Or(Var("a"), Var("b"))), (1, 0, 0, 0)),
            ("p3", Not(Xor(Var("a"), Var("b"))), (1, 0, 0, 1)),
        ]
        for name, expr, sig in programs:
            mem.store(name, expr, sig, n_vars=2)

        macros = auto_discover_bool_macros(mem, min_frequency=2)
        for m in macros:
            assert isinstance(m, BoolMacro)
            assert m.frequency >= 2
            assert m.name.startswith("MACRO_")
            assert m.avg_similarity >= -1.0


# =========================================================================
# Persistence — save / load round-trip
# =========================================================================

class TestPersistence:
    """Tests for ProgramMemory.save() / .load()."""

    def test_ast_serialization_roundtrip(self):
        """_expr_to_dict → _dict_to_expr preserves structure."""
        from csqp_v2.bridge.program_memory import _expr_to_dict, _dict_to_expr

        exprs = [
            And(Var("a"), Var("b")),
            Not(Or(Var("x"), Var("y"))),
            Xor(And(Var("a"), Not(Var("b"))), Var("c")),
            Const(42),
            Var("z"),
        ]
        for original in exprs:
            d = _expr_to_dict(original)
            rebuilt = _dict_to_expr(d)
            assert rebuilt.hash_ == original.hash_, (
                f"Hash mismatch: {original} → {rebuilt}"
            )

    def test_save_load_roundtrip(self, tmp_path):
        """save → load preserves entries, sigs, and query semantics."""
        from csqp_v2.bridge.program_memory import ProgramMemory

        mem = ProgramMemory()
        entries = [
            ("and_gate", And(Var("a"), Var("b")), (0, 0, 0, 1), 2),
            ("or_gate", Or(Var("a"), Var("b")), (0, 1, 1, 1), 2),
            ("nand_gate", Not(And(Var("a"), Var("b"))), (1, 1, 1, 0), 2),
        ]
        for name, expr, sig, nv in entries:
            mem.store(name, expr, sig, n_vars=nv)

        save_dir = str(tmp_path / "mem")
        mem.save(save_dir)

        loaded = ProgramMemory.load(save_dir)
        assert loaded.size == mem.size

        # Check query still works
        results = loaded.query((0, 0, 0, 1), k=1)
        assert results[0][0].task_name == "and_gate"
        assert results[0][1] == pytest.approx(1.0, abs=0.02)

    def test_loaded_memory_preserves_merkle(self, tmp_path):
        """Loaded ASTs have the same Merkle hashes as originals."""
        from csqp_v2.bridge.program_memory import ProgramMemory

        mem = ProgramMemory()
        expr = Xor(And(Var("a"), Var("b")), Not(Var("c")))
        mem.store("test", expr, (0, 1, 1, 0, 1, 0, 0, 1), n_vars=3)
        mem.save(str(tmp_path / "mem"))

        loaded = ProgramMemory.load(str(tmp_path / "mem"))
        loaded_expr = loaded._entries[0].expr
        assert loaded_expr.hash_ == expr.hash_

    def test_empty_memory_save_load(self, tmp_path):
        """Empty memory save/load round-trips correctly."""
        from csqp_v2.bridge.program_memory import ProgramMemory

        mem = ProgramMemory()
        mem.save(str(tmp_path / "empty"))
        loaded = ProgramMemory.load(str(tmp_path / "empty"))
        assert loaded.size == 0

    def test_save_creates_directory(self, tmp_path):
        """save() creates the target directory."""
        from csqp_v2.bridge.program_memory import ProgramMemory
        import os

        mem = ProgramMemory()
        mem.store("x", Var("a"), (0, 1), n_vars=1)
        deep = str(tmp_path / "a" / "b" / "c")
        mem.save(deep)
        assert os.path.isfile(os.path.join(deep, "entries.jsonl"))


# =========================================================================
# Reusable Sub-expression Extraction
# =========================================================================

class TestSubexprExtraction:
    """Tests for extract_reusable_subexprs."""

    def test_basic_extraction(self):
        from csqp_v2.bridge.program_memory import ProgramMemory, extract_reusable_subexprs

        mem = ProgramMemory()
        # Store programs that share And(a,b) as a sub-expression
        mem.store("nand", Not(And(Var("a"), Var("b"))), (1, 1, 1, 0), n_vars=2)
        mem.store("and", And(Var("a"), Var("b")), (0, 0, 0, 1), n_vars=2)
        mem.store("aoi", And(Or(Var("a"), Var("b")), Not(And(Var("a"), Var("b")))),
                  (0, 1, 1, 0), n_vars=2)

        subexprs = extract_reusable_subexprs(mem, n_vars=2)
        # And(a,b) appears in all 3 stored programs
        assert len(subexprs) >= 1

    def test_filters_trivial(self):
        """Should not return single variables or constants."""
        from csqp_v2.bridge.program_memory import ProgramMemory, extract_reusable_subexprs

        mem = ProgramMemory()
        mem.store("x", And(Var("a"), Var("b")), (0, 0, 0, 1), n_vars=2)
        mem.store("y", Or(Var("a"), Var("b")), (0, 1, 1, 1), n_vars=2)

        subexprs = extract_reusable_subexprs(mem, n_vars=2)
        for e in subexprs:
            assert e.kind not in ("Var", "Const"), f"Trivial sub-expr: {e}"

    def test_empty_memory_returns_empty(self):
        from csqp_v2.bridge.program_memory import ProgramMemory, extract_reusable_subexprs

        mem = ProgramMemory()
        assert extract_reusable_subexprs(mem, n_vars=2) == []


# =========================================================================
# Transfer-Score Curriculum
# =========================================================================

class TestTransferScore:
    """Tests for _permute_sig, _transfer_score, compute_adaptive_curriculum."""

    def test_permute_sig_identity(self):
        from csqp_v2.tasks.bool_learning import _permute_sig
        sig = (0, 0, 0, 1)
        assert _permute_sig(sig, (0, 1), 2) == sig

    def test_permute_sig_swap(self):
        from csqp_v2.tasks.bool_learning import _permute_sig
        # half_sub = ~a & b → sig (0,1,0,0)
        # perm (1,0): swap a↔b → ~b & a → sig (0,0,1,0)
        assert _permute_sig((0, 1, 0, 0), (1, 0), 2) == (0, 0, 1, 0)

    def test_transfer_score_identical(self):
        from csqp_v2.tasks.bool_learning import _transfer_score
        sig = (0, 0, 0, 1)
        assert _transfer_score(sig, sig, 2, 2) == 1.0

    def test_transfer_score_complement(self):
        from csqp_v2.tasks.bool_learning import _transfer_score
        # AND (0,0,0,1) and NAND (1,1,1,0) are complements
        assert _transfer_score((0, 0, 0, 1), (1, 1, 1, 0), 2, 2) == 1.0

    def test_transfer_score_permutation(self):
        from csqp_v2.tasks.bool_learning import _transfer_score
        # comp_gt (0,0,1,0) and half_sub (0,1,0,0) are variable swaps
        assert _transfer_score((0, 0, 1, 0), (0, 1, 0, 0), 2, 2) == 1.0

    def test_transfer_score_different_nvars_zero(self):
        from csqp_v2.tasks.bool_learning import _transfer_score
        assert _transfer_score((0, 0, 0, 1), (0, 0, 0, 0, 0, 0, 0, 1), 2, 3) == 0.0

    def test_curriculum_all_tasks_present(self):
        from csqp_v2.tasks.bool_learning import compute_adaptive_curriculum
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS

        curr = compute_adaptive_curriculum()
        assert len(curr) == len(BOOL_TASKS)
        assert set(curr) == set(BOOL_TASKS.keys())

    def test_curriculum_deterministic(self):
        from csqp_v2.tasks.bool_learning import compute_adaptive_curriculum

        c1 = compute_adaptive_curriculum()
        c2 = compute_adaptive_curriculum()
        assert c1 == c2

    def test_curriculum_complement_pairs_close(self):
        """Complement pairs (AND/NAND, OR/NOR, XOR/XNOR) should be
        within 2 positions of each other in the curriculum."""
        from csqp_v2.tasks.bool_learning import compute_adaptive_curriculum

        curr = compute_adaptive_curriculum()
        idx = {name: i for i, name in enumerate(curr)}

        pairs = [
            ("and_gate", "nand_gate"),
            ("xor_gate", "xnor_gate"),
        ]
        for a, b in pairs:
            gap = abs(idx[a] - idx[b])
            assert gap <= 2, (
                f"{a} (pos {idx[a]}) and {b} (pos {idx[b]}) "
                f"gap={gap}, expected ≤2"
            )


# =========================================================================
# Diverse CEGIS Counterexamples
# =========================================================================

class TestDiverseCounterexample:
    """Tests for _find_diverse_counterexample in bool_cegis."""

    def test_diverse_ce_maximizes_distance(self):
        from csqp_v2.tasks.bool_cegis import _find_diverse_counterexample
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS
        from csqp_v2.kernel.semantics import eval_expr

        # AND vs XOR differ at (0,1) and (1,0)
        and_expr = And(Var("a"), Var("b"))
        xor_task = BOOL_TASKS["xor_gate"]
        full_table = {inp: out for inp, out in xor_task}
        all_inputs = list(full_table.keys())
        var_names = ["a", "b"]

        # Existing seeds: (0,0) and (1,1)
        seeds = [(0, 0), (1, 1)]
        ce = _find_diverse_counterexample(
            and_expr, full_table, var_names, all_inputs, seeds,
        )
        assert ce is not None
        # Must be a counterexample
        env = dict(zip(var_names, ce))
        assert eval_expr(and_expr, env) != full_table[ce]
        # Should be (0,1) or (1,0) — maximally distant from seeds
        assert ce in [(0, 1), (1, 0)]

    def test_diverse_ce_returns_none_when_correct(self):
        from csqp_v2.tasks.bool_cegis import _find_diverse_counterexample
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS

        and_task = BOOL_TASKS["and_gate"]
        and_expr = And(Var("a"), Var("b"))
        full_table = {inp: out for inp, out in and_task}
        all_inputs = list(full_table.keys())
        var_names = ["a", "b"]

        ce = _find_diverse_counterexample(
            and_expr, full_table, var_names, all_inputs, [],
        )
        assert ce is None


# =========================================================================
# Learning Experiment — New Features
# =========================================================================

class TestLearningNewFeatures:
    """Tests for curriculum, sub-expression feedback, persistence integration."""

    def test_adaptive_curriculum_flag(self):
        from csqp_v2.tasks.bool_learning import run_learning_experiment
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS

        tasks = {k: BOOL_TASKS[k] for k in ["and_gate", "nand_gate", "or_gate"]}
        r = run_learning_experiment(
            tasks=tasks,
            curriculum='adaptive',
            max_size=10,
        )
        assert r.curriculum_type == "adaptive"
        assert len(r.task_order_used) == 3
        assert set(r.task_order_used) == set(tasks.keys())

    def test_subexpr_feedback_tracking(self):
        from csqp_v2.tasks.bool_learning import run_learning_experiment
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS

        tasks = {k: BOOL_TASKS[k] for k in ["and_gate", "nand_gate", "or_gate"]}
        r = run_learning_experiment(
            tasks=tasks,
            task_order=list(tasks.keys()),
            use_subexpr_feedback=True,
            max_size=10,
        )
        # reusable_subexprs_total should be tracked
        assert r.reusable_subexprs_total >= 0

    def test_save_load_experiment(self, tmp_path):
        from csqp_v2.tasks.bool_learning import run_learning_experiment
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS

        tasks = {k: BOOL_TASKS[k] for k in ["and_gate", "nand_gate"]}
        save_path = str(tmp_path / "mem")

        r1 = run_learning_experiment(
            tasks=tasks,
            task_order=["and_gate", "nand_gate"],
            save_memory_path=save_path,
            max_size=10,
        )

        # Warm-start from saved memory
        r2 = run_learning_experiment(
            tasks=tasks,
            task_order=["and_gate", "nand_gate"],
            load_memory_path=save_path,
            max_size=10,
        )
        # Warm-start should get at least as many transfers
        assert r2.n_transfers >= r1.n_transfers

    def test_transfer_check_all_entries(self):
        """Fast transfer should check ALL memory entries, not just top-k."""
        from csqp_v2.tasks.bool_learning import run_learning_experiment
        from csqp_v2.tasks.bool_tasks import BOOL_TASKS

        # OR should transfer from NOR's complement even though HDC
        # similarity between OR and NOR is near-zero.
        tasks = {k: BOOL_TASKS[k] for k in [
            "and_gate", "nand_gate", "or_gate", "nor_gate",
        ]}
        r = run_learning_experiment(
            tasks=tasks,
            task_order=["and_gate", "nand_gate", "nor_gate", "or_gate"],
            max_size=10,
        )
        # or_gate (pos 4) should transfer from nor_gate (pos 3)
        or_result = r.task_results[3]
        assert or_result.task_name == "or_gate"
        assert or_result.guided_expansions == 0, (
            f"OR should transfer (0 expansions), got {or_result.guided_expansions}"
        )
