"""Tests for modal/retrieval.py and cross-modal memory."""
import torch
import pytest

from csqp_v2.modal.text_encoder import TextEncoder
from csqp_v2.modal.io_encoder import IOEncoder
from csqp_v2.bridge.enc_sym import EncSym
from csqp_v2.modal.retrieval import (
    CrossModalMemory,
    MemoryEntry,
    Modality,
    cross_modal_retrieve,
    build_memory,
)
from csqp_v2.modal.modal_trainer import AnnotatedTask


@pytest.fixture
def encoders():
    text_enc = TextEncoder(embed_dim=32)
    io_enc = IOEncoder(embed_dim=32)
    prog_enc = EncSym(embed_dim=32)
    return text_enc, io_enc, prog_enc


@pytest.fixture
def populated_memory(encoders):
    text_enc, io_enc, prog_enc = encoders
    text_enc.eval()
    io_enc.eval()
    prog_enc.eval()

    memory = CrossModalMemory()
    with torch.no_grad():
        for name, desc, ios, summ in [
            ("square", "compute the square", [(0, 0), (1, 1), (2, 4)], "Mul(V0,V0)"),
            ("double", "compute double", [(0, 0), (1, 2), (2, 4)], "Add(V0,V0)"),
            ("identity", "return unchanged", [(0, 0), (1, 1), (2, 2)], "V0"),
        ]:
            entry = MemoryEntry(
                task_name=name,
                description=desc,
                io_pairs=ios,
                program_summary=summ,
                text_embedding=text_enc.encode(desc),
                io_embedding=io_enc.encode(ios),
                program_embedding=prog_enc.encode_single(summ),
            )
            memory.add(entry)
    return memory


class TestCrossModalMemory:

    def test_add_and_size(self):
        mem = CrossModalMemory()
        assert mem.size == 0
        mem.add(MemoryEntry(task_name="test"))
        assert mem.size == 1

    def test_upsert(self):
        mem = CrossModalMemory()
        mem.add(MemoryEntry(task_name="test", description="v1"))
        mem.add(MemoryEntry(task_name="test", description="v2"))
        assert mem.size == 1
        assert mem.get("test").description == "v2"

    def test_retrieve_returns_sorted(self, populated_memory):
        # Query with one entry's own embedding — it should be the top result
        entry = populated_memory.get("square")
        results = populated_memory.retrieve(
            entry.text_embedding, Modality.TEXT, k=3,
        )
        assert len(results) == 3
        # Top result should be "square" itself (highest self-similarity)
        assert results[0][0].task_name == "square"
        # Scores should be descending
        scores = [s for _, s in results]
        assert scores == sorted(scores, reverse=True)

    def test_retrieve_k_larger_than_memory(self, populated_memory):
        entry = populated_memory.get("square")
        results = populated_memory.retrieve(
            entry.text_embedding, Modality.TEXT, k=100,
        )
        assert len(results) == 3  # only 3 entries exist

    def test_empty_memory_retrieve(self):
        mem = CrossModalMemory()
        results = mem.retrieve(torch.zeros(32), Modality.TEXT, k=5)
        assert results == []


class TestCrossModalRetrieve:

    def test_text_query(self, encoders, populated_memory):
        text_enc, io_enc, prog_enc = encoders
        results = cross_modal_retrieve(
            "compute the square",
            Modality.TEXT,
            populated_memory,
            text_enc=text_enc,
            k=2,
        )
        assert len(results) == 2
        # Each result is (MemoryEntry, float)
        assert hasattr(results[0][0], "task_name")

    def test_io_query(self, encoders, populated_memory):
        text_enc, io_enc, prog_enc = encoders
        results = cross_modal_retrieve(
            [(0, 0), (1, 1), (2, 4)],
            Modality.IO,
            populated_memory,
            io_enc=io_enc,
            target_modality=Modality.IO,
            k=2,
        )
        assert len(results) == 2

    def test_program_query(self, encoders, populated_memory):
        text_enc, io_enc, prog_enc = encoders
        results = cross_modal_retrieve(
            "Mul(V0,V0)",
            Modality.PROGRAM,
            populated_memory,
            prog_enc=prog_enc,
            target_modality=Modality.PROGRAM,
            k=2,
        )
        assert len(results) == 2

    def test_missing_encoder_raises(self, populated_memory):
        with pytest.raises(ValueError, match="text_enc required"):
            cross_modal_retrieve(
                "test", Modality.TEXT, populated_memory, k=1,
            )


class TestBuildMemory:

    def test_build_memory_from_annotations(self, encoders):
        text_enc, io_enc, prog_enc = encoders
        annotations = [
            AnnotatedTask(
                name="square",
                description="compute the square",
                io_pairs=[(0, 0), (1, 1), (2, 4)],
                solution_summaries=["Mul(V0,V0)"],
            ),
            AnnotatedTask(
                name="double",
                description="compute double",
                io_pairs=[(0, 0), (1, 2)],
                solution_summaries=[],
            ),
        ]
        memory = build_memory(annotations, text_enc, io_enc, prog_enc)
        assert memory.size == 2

        sq = memory.get("square")
        assert sq.text_embedding is not None
        assert sq.io_embedding is not None
        assert sq.program_embedding is not None

        db = memory.get("double")
        assert db.text_embedding is not None
        assert db.io_embedding is not None
        assert db.program_embedding is None  # no solution
