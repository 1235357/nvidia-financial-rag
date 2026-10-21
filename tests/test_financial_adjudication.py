"""Synthetic byte-only contracts: these files are deliberately not valid PDFs."""
from copy import deepcopy
from hashlib import sha256
import importlib
import importlib.util
import json
import os
from pathlib import Path

import pytest


def enc(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(body):
    return sha256(body).hexdigest()


def test_public_api_is_available():
    assert importlib.util.find_spec("nvidia_rag.financial_adjudication") is not None


@pytest.fixture
def api():
    return importlib.import_module("nvidia_rag.financial_adjudication")


@pytest.fixture
def supplied(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    pdf = b"synthetic source bytes; NO PDF parser is used\n"
    (root / "report.pdf").write_bytes(pdf)
    pdfhash = digest(pdf)
    registry = {"schema_version": 1, "sources": [{
        "document_id": "report", "filename": "report.pdf", "label": "Source",
        "sha256": pdfhash, "url": "https://example.invalid/report.pdf"}]}
    rb = enc(registry)
    declarations = {"schema_version": 1, "source_registry_sha256": digest(rb),
        "reports": [{"document_id": "report", "pdf_sha256": pdfhash,
          "fiscal_year": 2025, "fiscal_quarter": None, "reviewed_by": "Supplied",
          "source_locator": "synthetic declaration"}]}
    spans = []
    literals = {"statement": "Consolidated Statements of Income",
        "unit": "(In millions, except per share data)", "row": "Revenue",
        "date": "Jan 26, 2025", "duration": "Year Ended", "value": "130,497",
        "currency": "$"}
    offset = 0
    for name, literal in literals.items():
        spans.append([name, {"start": offset, "end": offset + len(literal),
            "literal": literal, "bbox": [1.0, 2.0, 3.0, 4.0]}])
        offset += len(literal) + 1
    cell = {"cell_id": "", "document_id": "report", "pdf_sha256": pdfhash,
        "physical_page": 144, "pdf_page_label": None, "fiscal_year": 2025,
        "fiscal_quarter": None,
        "parser_profile": "annual-income-source-v1;PyMuPDF;text-sort-true;no-normalization;code-points",
        "pymupdf_version": "synthetic", "page_text_sha256": digest(b"native text"),
        "row_path": "monetary/revenue", "row_literal": "Revenue",
        "column_number": 1, "column_role": "current", "period_end": "2025-01-26",
        "duration_months": None, "amount": "130497", "value_literal": "130,497",
        "unit_kind": "monetary", "scale": "1000000", "currency_literal": "$",
        "currency_normalization": "dollar-symbol;ISO-currency-unverified", "bindings": spans}
    identity = {key: value for key, value in cell.items() if key != "cell_id"}
    cell["cell_id"] = digest(enc(identity)[:-1])
    index = {"reports": [["report", pdfhash, 2025, None]], "cells": [cell], "omissions": []}
    exposure = {"purpose": "development", "development_exposed": True,
        "frozen_on": "2026-10-14", "registration_note": "Exposed synthetic development control"}
    questions = [{"question_id": f"dev-{i}", "query": f"Unchanged question {i}?",
        "answerable": True, "evidence_pages": [144], "evidence_document_ids": ["report"],
        "evaluation_usage": exposure} for i in range(3)]
    qb = b"".join(enc(row) for row in questions)
    provenance = {"rows": [{"document_id": "report", "extracted_page_text_sha256": digest(b"other text"),
        "filename": "report.pdf", "method": "supplied anchor", "page_label_scope": "nonexhaustive",
        "pdf_page_one_based": 144, "question_id": row["question_id"],
        "source_pdf_sha256": pdfhash, "spatial_table_or_human_adjudication": False}
        for row in questions]}
    plan = {"schema_version": 1, "kind": "financial-source-plan",
        "questions_sha256": digest(qb), "registry_sha256": digest(rb),
        "fiscal_declarations_sha256": digest(enc(declarations)), "native_index_sha256": digest(enc(index)),
        "provenance_sha256": digest(enc(provenance)), "supersedes_packet_sha256": None,
        "rows": [{"question_id": row["question_id"], "query_sha256": digest(row["query"].encode()),
            "exposure": exposure, "proposed_outcome": "evidence", "candidate_cell_ids": [cell["cell_id"]],
            "rationale_ids": []} for row in questions], "rationales": []}
    paths = {}
    for arg, filename, body in [("questions_path", "questions.jsonl", qb),
        ("source_registry_path", "registry.json", rb),
        ("fiscal_declarations_path", "declarations.json", enc(declarations)),
        ("cell_index_path", "index.json", enc(index)),
        ("source_plan_path", "plan.json", enc(plan)),
        ("provenance_path", "provenance.json", enc(provenance))]:
        paths[arg] = root / filename
        paths[arg].write_bytes(body)
    return {"args": {**paths, "source_dir": root, "rationale_dir": None},
        "plan": plan, "questions": questions, "cell": cell, "index": index,
        "registry": registry, "root": root, "tmp": tmp_path}


def prepare(api, supplied, name="prepared"):
    output = supplied["tmp"] / name
    result = api.prepare_financial_review(**supplied["args"], output_dir=output)
    return output, result


def decision(packet, index=0, verdict="accept", kind="assistant"):
    row = packet["rows"][index]
    checks = {key: None for key in ("question_matches_task", "source_identity", "statement",
        "row", "period", "unit", "value", "locator", "negative_basis")}
    selected, rationales = [], []
    hashes = [packet["input_manifest"][0]["sha256"]]
    method = "registry_and_capability"
    if verdict == "accept" and row["proposed_outcome"] == "evidence":
        candidate = row["source_candidates"][0]
        selected = [candidate["native_cell_id"]]
        hashes = [candidate["native_cell"]["pdf_sha256"], candidate["native_cell_sha256"]]
        checks.update({key: True for key in checks if key != "negative_basis"})
        method = "original_pdf_visual"
    elif verdict == "accept":
        rationales = [r["rationale_id"] for r in row["rationales"]]
        hashes = [r["artifact_sha256"] for r in row["rationales"]]
        hashes += [i["sha256"] for i in packet["input_manifest"]
                   if i["name"] in ("inputs/registry.json", "inputs/source-plan.json")]
        checks.update({key: True for key in ("question_matches_task", "source_identity", "locator", "negative_basis")})
    return {"verdict": verdict, "outcome": row["proposed_outcome"] if verdict == "accept" else None,
        "selected_cell_ids": selected, "reviewed_rationale_ids": rationales, "checks": checks,
        "reviewer": {"display_name": "Supplied reviewer", "reviewer_kind": kind,
            "identity_assurance": "operator_attested_unverified", "relationship": "independent_attested",
            "process": "Inspected synthetic fixture", "authority_locator": None},
        "inspection": {"method": method, "inspected_sha256s": hashes,
            "source_locator": "supplied bounded locator", "source_check": "Source limitation reviewed",
            "reviewed_at_utc": "2026-10-20T12:00:00Z"}, "note": "Supplied decision, not verified identity"}


def import_decisions(api, supplied, prepared, decisions, name="imported", predecessor=None):
    review = json.loads((prepared / "review.json").read_bytes())
    for row, value in zip(review["rows"], decisions):
        row["decision"] = value
    path = supplied["tmp"] / f"{name}-review.json"
    path.write_bytes(enc(review))
    output = supplied["tmp"] / name
    result = api.import_financial_review(packet_dir=prepared, review_path=path,
        source_dir=supplied["root"], output_dir=output, predecessor_dir=predecessor)
    return output, result


def rewrite_input(supplied, key, value):
    supplied["args"][key].write_bytes(enc(value))
    plan = supplied["plan"]
    binding = {"cell_index_path": "native_index_sha256", "source_registry_path": "registry_sha256",
        "fiscal_declarations_path": "fiscal_declarations_sha256", "provenance_path": "provenance_sha256"}[key]
    plan[binding] = digest(enc(value))
    supplied["args"]["source_plan_path"].write_bytes(enc(plan))


def test_prepare_preserves_three_questions_and_null_decisions(api, supplied):
    directory, result = prepare(api, supplied)
    loaded = api.load_financial_bundle(directory)
    packet = loaded["packet"]
    assert result["financial_packet_commit_sha256"] == digest((directory / "commit.json").read_bytes())
    assert [r["query"] for r in packet["rows"]] == [r["query"] for r in supplied["questions"]]
    assert all(r["decision"] is None for r in loaded["review"]["rows"])
    assert packet["rows"][0]["source_candidates"][0]["native_cell"] == supplied["cell"]
    assert packet["rows"][0]["warnings"] == ["TEXT_REPRESENTATIONS_NOT_MAPPED", "NONEXHAUSTIVE_PAGE_ANCHORS",
        "PRINTED_PAGE_LABEL_UNKNOWN", "ISO_CURRENCY_UNVERIFIED"]
    assert str(supplied["root"] / "report.pdf") in (directory / "review.txt").read_text(encoding="utf-8")
    assert packet["limits"]["reviewer_authentication"] == "unestablished"


def test_accept_exports_exact_cell_and_existing_parser_schema(api, supplied):
    directory, p = prepare(api, supplied)
    output, result = import_decisions(api, supplied, directory, [decision(p["packet"]), None, None])
    loaded = api.load_financial_bundle(output)
    from nvidia_rag.evaluation_inputs import parse_questions
    questions = parse_questions((output / "accepted-questions.jsonl").read_bytes())
    assert len(questions) == 1
    truth = questions[0].financial_ground_truth
    assert len(truth) == 9
    assert truth["value"] == "130497"
    assert json.loads(truth["period"]) == {"duration_months": None, "period_end": "2025-01-26", "period_kind": "fiscal_year"}
    assert json.loads(truth["unit"]) == {"currency_literal": "$", "currency_normalization": "dollar-symbol;ISO-currency-unverified", "scale": "1000000", "unit_kind": "monetary"}
    assert truth["source_locator"] == f'financial-ledger:{digest((output / "ledger.json").read_bytes())}#dev-0'
    assert loaded["ledger"]["summary"]["states"] == {"accepted": 1, "unreviewed": 2, "rejected": 0, "disputed": 0, "deferred": 0}
    assert result["financial_import_commit_sha256"] == digest((output / "commit.json").read_bytes())


@pytest.mark.parametrize("check", ["question_matches_task", "source_identity", "statement", "row", "period", "unit", "value", "locator"])
@pytest.mark.parametrize("value", [False, None, 0, 1])
def test_false_unknown_or_numeric_positive_check_cannot_accept(api, supplied, check, value):
    directory, p = prepare(api, supplied)
    d = decision(p["packet"])
    d["checks"][check] = value
    with pytest.raises(api.FinancialAdjudicationError) as error:
        import_decisions(api, supplied, directory, [d, None, None])
    assert error.value.code == "INVALID_DECISION"
    assert not (supplied["tmp"] / "imported").exists()


@pytest.mark.parametrize("field,value", [("physical_page", True), ("physical_page", 1.0),
    ("duration_months", 12), ("duration_months", False), ("fiscal_quarter", 1),
    ("amount", "1e3"), ("amount", "01"), ("currency_literal", "USD"),
    ("column_role", "unknown"), ("column_number", True), ("scale", "0")])
def test_invalid_native_cell_fields_fail(api, supplied, field, value):
    supplied["index"]["cells"][0][field] = value
    rewrite_input(supplied, "cell_index_path", supplied["index"])
    with pytest.raises(api.FinancialAdjudicationError):
        prepare(api, supplied)
    assert not (supplied["tmp"] / "prepared").exists()


def test_mixed_states_keep_denominator_and_empty_export(api, supplied):
    directory, p = prepare(api, supplied)
    decisions = [decision(p["packet"], i, verdict=v, kind="human_attested")
                 for i, v in enumerate(("reject", "dispute", "defer"))]
    out, _ = import_decisions(api, supplied, directory, decisions)
    ledger = api.load_financial_bundle(out)["ledger"]
    assert ledger["summary"]["rows"] == 3
    assert ledger["summary"]["states"] == {"accepted": 0, "unreviewed": 0, "rejected": 1, "disputed": 1, "deferred": 1}
    assert ledger["summary"]["supplied_reviewer_kinds"]["human_attested"] == 3
    assert ledger["limits"]["human_gold_status"] == "not_assessed"
    assert ledger["summary"]["accepted_yield"] == 0
    assert (out / "accepted-questions.jsonl").read_bytes() == b""


def negatives(supplied):
    plan = supplied["plan"]
    directory = supplied["root"] / "rationales"
    directory.mkdir()
    plan["rationales"] = []
    for i, (kind, outcome, basis) in enumerate([
        ("registry-absence", "refuse", {"absent_document_id": "missing-report"}),
        ("request-contradiction", "clarify", {"conflicting_terms": ["annual period", "three month period"]}),
        ("experiment-capability", "unsupported", {"capability_id": "no-fx", "description": "No exchange rates"})]):
        row = plan["rows"][i]
        artifact = {"schema_version": 1, "kind": kind, "registry_sha256": plan["registry_sha256"],
            "query_sha256": row["query_sha256"], "source_document_ids": [],
            "source_locator": "bounded supplied limitation", "assertion": "Supplied basis", "basis": basis}
        body = enc(artifact)
        filename = f"rationale-{i}.json"
        (directory / filename).write_bytes(body)
        descriptor = {"rationale_id": f"r-{i}", "kind": kind, "artifact_filename": filename,
            "artifact_sha256": digest(body), "source_document_ids": [],
            "source_locator": artifact["source_locator"], "assertion": artifact["assertion"]}
        plan["rationales"].append(descriptor)
        row.update(proposed_outcome=outcome, candidate_cell_ids=[], rationale_ids=[f"r-{i}"])
    supplied["args"]["source_plan_path"].write_bytes(enc(plan))
    supplied["args"]["rationale_dir"] = directory
    return directory


def test_three_negative_outcomes_require_no_positive_cell(api, supplied):
    negatives(supplied)
    directory, p = prepare(api, supplied)
    out, _ = import_decisions(api, supplied, directory, [decision(p["packet"], i) for i in range(3)])
    loaded = api.load_financial_bundle(out)
    assert loaded["ledger"]["summary"]["accepted_outcomes"] == {"evidence": 0, "refuse": 1, "clarify": 1, "unsupported": 1}
    rows = [json.loads(row) for row in (out / "accepted-questions.jsonl").read_bytes().splitlines()]
    assert all(row["answerable"] is False and row["evidence_pages"] == [] and row["evidence_document_ids"] == []
        and row["financial_ground_truth"] is None and row["expected_answer"] is None for row in rows)


@pytest.mark.parametrize("mutation", ["query", "registry", "unknown_basis", "present_absent", "positive_field"])
def test_rationale_body_is_typed_and_exactly_bound(api, supplied, mutation):
    directory = negatives(supplied)
    path = directory / "rationale-0.json"
    value = json.loads(path.read_bytes())
    if mutation == "query": value["query_sha256"] = "0" * 64
    if mutation == "registry": value["registry_sha256"] = "0" * 64
    if mutation == "unknown_basis": value["basis"]["guessed"] = True
    if mutation == "present_absent": value["basis"]["absent_document_id"] = "report"
    if mutation == "positive_field": value["amount"] = "130497"
    body = enc(value)
    path.write_bytes(body)
    supplied["plan"]["rationales"][0]["artifact_sha256"] = digest(body)
    supplied["args"]["source_plan_path"].write_bytes(enc(supplied["plan"]))
    with pytest.raises(api.FinancialAdjudicationError) as error:
        prepare(api, supplied)
    assert error.value.code == "INVALID_RATIONALE"


@pytest.mark.parametrize("mutation", ["row_order", "query", "extra", "duplicate"])
def test_review_immutable_fields_cannot_change(api, supplied, mutation):
    directory, _ = prepare(api, supplied)
    review = json.loads((directory / "review.json").read_bytes())
    if mutation == "row_order": review["rows"].reverse()
    if mutation == "query": review["rows"][0]["query_sha256"] = "0" * 64
    if mutation == "extra": review["rows"][0]["amount"] = "7"
    if mutation == "duplicate": review["rows"].append(review["rows"][0])
    path = supplied["tmp"] / "edited.json"
    path.write_bytes(enc(review))
    with pytest.raises(api.FinancialAdjudicationError):
        api.import_financial_review(packet_dir=directory, review_path=path, source_dir=supplied["root"], output_dir=supplied["tmp"] / "bad")
    assert not (supplied["tmp"] / "bad").exists()


def test_dev_exposure_is_monotone(api, supplied):
    supplied["plan"]["rows"][0]["exposure"] = {**supplied["plan"]["rows"][0]["exposure"], "development_exposed": False}
    supplied["args"]["source_plan_path"].write_bytes(enc(supplied["plan"]))
    with pytest.raises(api.FinancialAdjudicationError) as error:
        prepare(api, supplied)
    assert error.value.code == "UNSUPPORTED_SPLIT"


@pytest.mark.parametrize("body", [b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":1e999}', b'{"a":"\\ud800"}',
    b'{"a":' + b'[' * 25 + b'0' + b']' * 25 + b'}'])
def test_strict_json_refuses_without_echoing(api, supplied, body):
    supplied["args"]["source_plan_path"].write_bytes(body)
    with pytest.raises(api.FinancialAdjudicationError) as error:
        prepare(api, supplied)
    assert str(error.value) == error.value.code
    assert not (supplied["tmp"] / "prepared").exists()


def test_pdf_mutation_import_and_existing_output_fail_closed(api, supplied):
    directory, _ = prepare(api, supplied)
    with pytest.raises(api.FinancialAdjudicationError) as error:
        prepare(api, supplied)
    assert error.value.code == "OUTPUT_EXISTS"
    (supplied["root"] / "report.pdf").write_bytes(b"changed source")
    with pytest.raises(api.FinancialAdjudicationError) as error:
        import_decisions(api, supplied, directory, [None] * 3)
    assert error.value.code in {"HASH_MISMATCH", "INPUT_CHANGED"}
    assert not (supplied["tmp"] / "imported").exists()
    # The loader verifies historical retained bytes without refreshing PDFs.
    assert api.load_financial_bundle(directory)["packet"]["rows"]


@pytest.mark.parametrize("target", ["ledger.json", "export-map.json", "accepted-questions.jsonl", "packet/packet.json"])
def test_output_tampering_or_extra_file_is_detected(api, supplied, target):
    directory, _ = prepare(api, supplied)
    out, _ = import_decisions(api, supplied, directory, [None] * 3)
    file = out / target
    file.write_bytes(file.read_bytes() + b" ")
    with pytest.raises(api.FinancialAdjudicationError):
        api.load_financial_bundle(out)


def test_rehashed_summary_forgery_is_rejected(api, supplied):
    directory, _ = prepare(api, supplied)
    out, _ = import_decisions(api, supplied, directory, [None] * 3)
    ledger = json.loads((out / "ledger.json").read_bytes())
    ledger["summary"]["states"]["accepted"] = 3
    body = enc(ledger)
    (out / "ledger.json").write_bytes(body)
    commit = json.loads((out / "commit.json").read_bytes())
    entry = next(x for x in commit["files"] if x["name"] == "ledger.json")
    entry.update(bytes=len(body), sha256=digest(body))
    (out / "commit.json").write_bytes(enc(commit))
    with pytest.raises(api.FinancialAdjudicationError):
        api.load_financial_bundle(out)


def test_predecessor_preserves_prior_bytes(api, supplied):
    directory, p = prepare(api, supplied)
    old, _ = import_decisions(api, supplied, directory, [None] * 3)
    before = {str(f.relative_to(old)): f.read_bytes() for f in old.rglob("*") if f.is_file()}
    new, _ = import_decisions(api, supplied, directory, [decision(p["packet"]), None, None], name="corrected", predecessor=old)
    assert api.load_financial_bundle(new)["ledger"]["predecessor"] == {
        "commit_sha256": digest(before["commit.json"]), "ledger_sha256": digest(before["ledger.json"])}
    assert before == {str(f.relative_to(old)): f.read_bytes() for f in old.rglob("*") if f.is_file()}


def test_fault_before_commit_leaves_incomplete_new_directory(api, supplied, monkeypatch):
    real = api._write_file
    def broken(path, body):
        if path.name == "review.txt":
            raise OSError("synthetic write failure")
        real(path, body)
    monkeypatch.setattr(api, "_write_file", broken)
    with pytest.raises(api.FinancialAdjudicationError) as error:
        prepare(api, supplied)
    assert error.value.code == "OUTPUT_WRITE_FAILED"
    out = supplied["tmp"] / "prepared"
    assert out.is_dir() and not (out / "commit.json").exists()
    with pytest.raises(api.FinancialAdjudicationError):
        api.load_financial_bundle(out)


def test_fault_after_commit_is_unacknowledged_but_readable(api, supplied, monkeypatch):
    real = api._write_file
    def broken(path, body):
        real(path, body)
        if path.name == "commit.json":
            raise OSError("synthetic postcommit failure")
    monkeypatch.setattr(api, "_write_file", broken)
    with pytest.raises(api.FinancialAdjudicationError) as error:
        prepare(api, supplied)
    assert error.value.code == "OUTPUT_WRITE_FAILED"
    assert api.load_financial_bundle(supplied["tmp"] / "prepared")["packet"]["rows"]


def test_same_byte_input_replacement_before_commit_is_detected(api, supplied, monkeypatch):
    real = api._write_file
    replaced = False
    def replace_source(path, body):
        nonlocal replaced
        real(path, body)
        if not replaced:
            replaced = True
            target = supplied["args"]["questions_path"]
            replacement = target.with_name("replacement.jsonl")
            replacement.write_bytes(target.read_bytes())
            replacement.replace(target)
    monkeypatch.setattr(api, "_write_file", replace_source)
    with pytest.raises(api.FinancialAdjudicationError) as error:
        prepare(api, supplied)
    assert error.value.code == "INPUT_CHANGED"
    assert not (supplied["tmp"] / "prepared" / "commit.json").exists()


@pytest.mark.parametrize("rationale_count", [49, 50])
def test_import_exact_graph_file_limit_and_one_over(api, supplied, rationale_count):
    plan = supplied["plan"]
    rationale_dir = supplied["root"] / "boundary-rationales"
    rationale_dir.mkdir()
    questions, proposals, descriptors = [], [], []
    for i in range(rationale_count):
        question = deepcopy(supplied["questions"][0])
        question.update(question_id=f"boundary-{i}", query=f"Synthetic absent report {i}?")
        questions.append(question)
        query_hash = digest(question["query"].encode())
        artifact = {"schema_version": 1, "kind": "registry-absence",
            "registry_sha256": plan["registry_sha256"], "query_sha256": query_hash,
            "source_document_ids": [], "source_locator": "synthetic registry boundary",
            "assertion": "Supplied synthetic absent-document basis",
            "basis": {"absent_document_id": f"missing-{i}"}}
        body = enc(artifact)
        filename = f"boundary-{i}.json"
        (rationale_dir / filename).write_bytes(body)
        descriptors.append({"rationale_id": f"boundary-{i}", "kind": "registry-absence",
            "artifact_filename": filename, "artifact_sha256": digest(body),
            "source_document_ids": [], "source_locator": artifact["source_locator"],
            "assertion": artifact["assertion"]})
        proposals.append({"question_id": question["question_id"], "query_sha256": query_hash,
            "exposure": question["evaluation_usage"], "proposed_outcome": "refuse",
            "candidate_cell_ids": [], "rationale_ids": [f"boundary-{i}"]})
    qb = b"".join(enc(q) for q in questions)
    supplied["args"]["questions_path"].write_bytes(qb)
    provenance = enc({"rows": []})
    supplied["args"]["provenance_path"].write_bytes(provenance)
    plan.update(questions_sha256=digest(qb), provenance_sha256=digest(provenance),
                rows=proposals, rationales=descriptors)
    supplied["args"]["source_plan_path"].write_bytes(enc(plan))
    supplied["args"]["rationale_dir"] = rationale_dir
    directory, _ = prepare(api, supplied)
    assert len(api._graph_read(directory)) == rationale_count + 10
    if rationale_count == 49:
        output, _ = import_decisions(api, supplied, directory, [None] * rationale_count)
        assert len(api._graph_read(output)) == 64
        assert api.load_financial_bundle(output)["ledger"]["summary"]["rows"] == 49
    else:
        with pytest.raises(api.FinancialAdjudicationError) as error:
            import_decisions(api, supplied, directory, [None] * rationale_count)
        assert error.value.code == "BUDGET_EXCEEDED"
        assert not (supplied["tmp"] / "imported").exists()


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows junction compatibility fixture")
def test_real_junction_refused_without_path_is_junction(api, supplied, monkeypatch):
    from _winapi import CreateJunction
    alias = supplied["tmp"] / "owned-junction"
    CreateJunction(str(supplied["root"]), str(alias))
    # Exercise the supported 3.11 API surface on this host: no is_junction method.
    monkeypatch.delattr(Path, "is_junction", raising=False)
    try:
        with pytest.raises(api.FinancialAdjudicationError) as error:
            api._path(alias, directory=True)
        assert error.value.code == "UNSAFE_PATH"
    finally:
        # rmdir removes this exact owned junction entry, never its target tree.
        alias.rmdir()
    assert (supplied["root"] / "report.pdf").read_bytes().startswith(b"synthetic source")
