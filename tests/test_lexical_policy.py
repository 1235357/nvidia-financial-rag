"""Opt-in period-word preservation; synthetic behavior, not financial quality."""
from __future__ import annotations

import json
from hashlib import sha256

import pytest

from nvidia_rag.core import Chunk
from nvidia_rag.retrieval import TfidfRetriever


def period_chunks(first, second):
    return [
        Chunk(chunk_id="first", document_id="report", page_number=1,
              text=f"Net income for {first} months"),
        Chunk(chunk_id="second", document_id="report", page_number=2,
              text=f"Net income for {second} months"),
    ]


@pytest.mark.parametrize("periods", [("two", "eight"), ("three", "six")])
def test_opt_in_keeps_distinct_period_queries_retrievable(periods):
    chunks = period_chunks(*periods)
    retriever = TfidfRetriever(chunks, stop_words=None)
    for index, period in enumerate(periods):
        query = f"  Net income for {period} months  "
        result = retriever.retrieve(query, top_k=1)
        assert result[0].chunk.chunk_id == chunks[index].chunk_id
        assert result[0].score == pytest.approx(1.0)


def test_legacy_default_is_unchanged_and_does_not_resolve_removed_period_words():
    chunks = period_chunks("two", "eight")
    default = TfidfRetriever(chunks)
    explicit = TfidfRetriever(chunks, stop_words="english")
    queries = ["Net income for two months", "Net income for eight months"]
    records = [[(r.chunk.chunk_id, r.score) for r in default.retrieve(q, top_k=2)]
               for q in queries]
    assert records[0] == records[1]
    assert records == [[(r.chunk.chunk_id, r.score) for r in explicit.retrieve(q, top_k=2)]
                       for q in queries]


@pytest.mark.parametrize("invalid", [True, False, "none", "financial", ["three"]])
def test_unknown_stopword_configuration_is_refused(invalid):
    with pytest.raises(ValueError):
        TfidfRetriever(period_chunks("two", "eight"), stop_words=invalid)


def test_new_backend_retains_raw_query_and_null_semantic_metadata(tmp_path):
    from test_evaluation_run import case
    from nvidia_rag.evaluation_run import load_completed_run, run_evaluation
    _, options = case(tmp_path, backend="lexical-no-stopwords")
    run_evaluation(**options)
    bundle = load_completed_run(options["output_dir"])
    assert bundle["freeze"]["config"]["backend"] == "lexical-no-stopwords"
    assert bundle["results"]["calls"][0]["query"] == "  Revenue?  "
    assert all(bundle["freeze"]["config"][key] is None for key in
               ("model_execution_origin", "model_name", "model_revision", "device", "local_files_only"))
    assert bundle["receipt"]["generation_runs"] == 0
    assert bundle["receipt"]["financial_correctness"] == "unestablished"


@pytest.mark.parametrize("changes", [
    {"vector_dir": "unused"}, {"model_cache_dir": "unused"},
    {"model_factory": lambda: None}, {"routing_policy": "source-bound-period"},
])
def test_new_backend_refuses_semantic_options_before_constructor(tmp_path, monkeypatch, changes):
    from test_evaluation_run import case
    from nvidia_rag.evaluation_run import run_evaluation
    _, options = case(tmp_path, backend="lexical-no-stopwords", **changes)
    monkeypatch.setattr("nvidia_rag.retrieval.TfidfRetriever",
                        lambda *a, **k: pytest.fail("constructor ran"))
    with pytest.raises(ValueError):
        run_evaluation(**options)
    assert not options["output_dir"].exists()


def test_actual_parent_worker_cli_accepts_new_backend(tmp_path, capsys):
    from test_evaluation_run import case
    from nvidia_rag.evaluation_cli import main
    from nvidia_rag.evaluation_run import load_completed_run
    _, options = case(tmp_path, backend="lexical-no-stopwords")
    arguments = ["run"]
    for key in ("artifact_dir", "source_registry", "questions", "output_dir", "mode", "backend", "top_k", "threshold"):
        arguments.extend(["--" + key.replace("_", "-"), str(options[key])])
    assert main(arguments) == 0
    capture = capsys.readouterr()
    status = json.loads(capture.out)
    assert status["status"] == "complete" and len(status["receipt_sha256"]) == 64
    assert "Revenue" not in capture.out and capture.err == ""
    assert load_completed_run(options["output_dir"])["freeze"]["config"]["backend"] == "lexical-no-stopwords"


@pytest.mark.parametrize("field,value", [
    ("model_execution_origin", "cached-local-only"),
    ("model_name", "BAAI/bge-small-en-v1.5"),
    ("model_revision", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
    ("device", "cpu"),
    ("local_files_only", True),
    ("backend", "lexical-no-stopwords-unknown"),
])
def test_rehashed_wrong_backend_metadata_is_refused(tmp_path, field, value):
    from test_evaluation_run import case
    from nvidia_rag.evaluation_inputs import canonical_json
    from nvidia_rag.evaluation_review import build_review_packet
    from nvidia_rag.evaluation_run import load_completed_run, run_evaluation
    _, options = case(tmp_path, backend="lexical-no-stopwords")
    run_evaluation(**options)
    run = options["output_dir"]
    freeze = json.loads((run / "freeze.json").read_bytes())
    freeze["config"][field] = value
    config_body = canonical_json(freeze["config"])
    (run / "inputs/config").write_bytes(config_body)
    freeze["inputs"]["config"].update(bytes=len(config_body), sha256=sha256(config_body).hexdigest())
    freeze_body = canonical_json(freeze)
    (run / "freeze.json").write_bytes(freeze_body)
    results = json.loads((run / "results.json").read_bytes())
    results["freeze_sha256"] = sha256(freeze_body).hexdigest()
    result_body = canonical_json(results)
    (run / "results.json").write_bytes(result_body)
    packet = build_review_packet(results, freeze_sha256=sha256(freeze_body).hexdigest(),
                                 results_sha256=sha256(result_body).hexdigest())
    (run / "review-packet.json").write_bytes(canonical_json(packet))
    receipt = json.loads((run / "receipt.json").read_bytes())
    receipt["files"] = {name: {"bytes": (run / name).stat().st_size,
                               "sha256": sha256((run / name).read_bytes()).hexdigest()}
                        for name in receipt["files"]}
    (run / "receipt.json").write_bytes(canonical_json(receipt))
    with pytest.raises(ValueError):
        load_completed_run(run)


@pytest.mark.parametrize("backend", ["lexical-no-stopwords-extra", "lexical-english"])
def test_unknown_lexical_backend_has_no_fallback(tmp_path, monkeypatch, backend):
    from test_evaluation_run import case
    from nvidia_rag.evaluation_run import run_evaluation
    _, options = case(tmp_path, backend=backend)
    monkeypatch.setattr("nvidia_rag.retrieval.TfidfRetriever",
                        lambda *a, **k: pytest.fail("constructor ran"))
    with pytest.raises(ValueError):
        run_evaluation(**options)
    assert not options["output_dir"].exists()


def test_new_lexical_backend_respects_explicit_scope(tmp_path):
    from test_evaluation_run import case
    from nvidia_rag.evaluation_run import load_completed_run, run_evaluation
    artifact, options = case(tmp_path, backend="lexical-no-stopwords",
                             document_ids=frozenset({"report"}))
    artifact.records[1]["text"] = "Revenue Revenue Revenue"
    artifact.sync()
    run_evaluation(**options)
    result = load_completed_run(options["output_dir"])
    assert result["freeze"]["config"]["document_ids"] == ["report"]
    assert [c["chunk"]["document_id"] for c in result["results"]["calls"][0]["candidates"]] == ["report"]
