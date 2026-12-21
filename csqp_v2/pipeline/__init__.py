# csqp.pipeline – SimpleWiki → Threads → Anchors → Templates → Eval pipeline

from .manifest import create_manifest, save_manifest, load_manifest
from .extract import iter_articles, iter_articles_capped, sanity_check
from .ingest import ingest_articles, iter_spans, load_spans
from .encode_spans import encode_and_save, load_threads, suggest_thresholds
from .index import build_index, save_anchors, load_anchors
from .retrieval_eval import run_retrieval_eval
from .induce import run_induction, load_templates, save_templates
from .evaluate import run_evaluation
from .bundle import save_bundle, load_bundle, ModelBundle

# NOTE: run_pipeline deliberately NOT imported here to avoid
# RuntimeWarning when invoked via `python -m csqp.pipeline.run`.
# Use:  from csqp_v2.pipeline.run import run_pipeline
