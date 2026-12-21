"""
test_corpus.py
--------------
Tests for csqp.lang.corpus — deterministic ingestion, tokenisation, chunking.
"""
import pytest
from csqp_v2.lang.corpus import (
    tokenize, normalize_text, doc_id,
    split_sentences, split_paragraphs, token_windows,
    Corpus, Span,
)


class TestTokenize:
    def test_basic(self):
        assert tokenize("hello world") == ["hello", "world"]

    def test_punctuation_split(self):
        toks = tokenize("hello, world!")
        assert "hello" in toks
        assert "," in toks
        assert "world" in toks
        assert "!" in toks

    def test_contractions(self):
        toks = tokenize("don't won't")
        assert "don't" in toks
        assert "won't" in toks

    def test_empty(self):
        assert tokenize("") == []

    def test_numbers(self):
        toks = tokenize("x = 42 + 3")
        assert "42" in toks
        assert "3" in toks

    def test_deterministic(self):
        t1 = tokenize("The quick brown fox.")
        t2 = tokenize("The quick brown fox.")
        assert t1 == t2


class TestNormalize:
    def test_strip_whitespace(self):
        assert normalize_text("  hello  ") == "hello"

    def test_collapse_internal(self):
        assert normalize_text("hello   world") == "hello world"

    def test_unicode_nfc(self):
        # Combining acute accent vs precomposed
        s1 = "caf\u0065\u0301"  # e + combining acute
        normed = normalize_text(s1)
        assert len(normed) <= len(s1)


class TestDocId:
    def test_deterministic(self):
        assert doc_id("hello") == doc_id("hello")

    def test_different_texts(self):
        assert doc_id("hello") != doc_id("world")

    def test_whitespace_insensitive(self):
        assert doc_id("hello  world") == doc_id("hello world")

    def test_hex_format(self):
        did = doc_id("test")
        assert len(did) == 64  # SHA-256 hex


class TestSentenceSplit:
    def test_basic(self):
        text = "Hello world. This is a test. And another."
        sents = split_sentences(text)
        assert len(sents) >= 2

    def test_single_sentence(self):
        sents = split_sentences("Just one sentence.")
        assert len(sents) == 1


class TestParagraphSplit:
    def test_basic(self):
        text = "First paragraph.\n\nSecond paragraph.\n\nThird."
        paras = split_paragraphs(text)
        assert len(paras) == 3

    def test_no_breaks(self):
        paras = split_paragraphs("Single paragraph.")
        assert len(paras) == 1


class TestTokenWindows:
    def test_basic(self):
        tokens = list("abcdefghij")  # 10 tokens
        windows = token_windows(tokens, window_size=4, overlap=1)
        assert len(windows) >= 3
        assert all(len(w) <= 4 for w in windows)

    def test_overlap(self):
        tokens = list(range(10))
        toks = [str(t) for t in tokens]
        windows = token_windows(toks, window_size=5, overlap=2)
        # Check overlap exists
        if len(windows) >= 2:
            set0 = set(windows[0])
            set1 = set(windows[1])
            assert len(set0 & set1) > 0

    def test_small_input(self):
        windows = token_windows(["a", "b"], window_size=10, overlap=2)
        assert len(windows) == 1
        assert windows[0] == ["a", "b"]


class TestCorpus:
    def test_ingest(self):
        corpus = Corpus()
        doc = corpus.ingest("Hello world. This is a test.")
        assert doc.doc_id
        assert len(doc.tokens) > 0
        assert "sentence" in doc.spans
        assert "paragraph" in doc.spans
        assert "window" in doc.spans

    def test_idempotent(self):
        corpus = Corpus()
        d1 = corpus.ingest("Same text.")
        d2 = corpus.ingest("Same text.")
        assert d1.doc_id == d2.doc_id
        assert len(corpus) == 1

    def test_multiple_docs(self):
        corpus = Corpus()
        corpus.ingest("First document about cats.")
        corpus.ingest("Second document about dogs.")
        assert len(corpus) == 2

    def test_get_spans(self):
        corpus = Corpus()
        corpus.ingest("Sentence one. Sentence two.")
        sents = corpus.get_spans("sentence")
        assert len(sents) >= 1
        assert all(isinstance(s, Span) for s in sents)

    def test_span_metadata(self):
        corpus = Corpus()
        doc = corpus.ingest("Hello world.")
        for span in doc.spans["sentence"]:
            assert span.doc_id == doc.doc_id
            assert span.span_id
            assert span.level == "sentence"
            assert len(span.tokens) > 0
