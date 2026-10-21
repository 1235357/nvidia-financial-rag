"""Finite development-only financial source review, without source extraction.

Hashes validate retained bytes and supplied judgments. They authenticate neither
reviewers nor financial truth. No model, PDF parser or network operation is used.
Every write creates a new bundle; only a fully validated commit is acknowledged.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import date, datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat


MIB = 1024 * 1024
MAX_INPUT_BYTES = 32 * MIB
MAX_GRAPH_BYTES = 96 * MIB
MAX_GRAPH_FILES = 64
MAX_PDF_BYTES = 64 * MIB
MAX_TOTAL_PDF_BYTES = 256 * MIB
CHECKS = ("question_matches_task", "source_identity", "statement", "row", "period",
          "unit", "value", "locator", "negative_basis")
OUTCOMES = ("evidence", "refuse", "clarify", "unsupported")
STATES = ("unreviewed", "accepted", "rejected", "disputed", "deferred")
LIMITS = {"reviewer_authentication": "unestablished", "independence": "unestablished",
          "generation_runs": 0, "financial_correctness": "unestablished_by_software"}
PROFILES = {
    "annual-income-source-v1;PyMuPDF;text-sort-true;no-normalization;code-points": "fiscal_year",
    "quarter-income-source-v1;PyMuPDF;text-sort-true;no-normalization;code-points": "months"}
INPUT_CAPS = {"inputs/questions.jsonl": MIB, "inputs/registry.json": MIB,
    "inputs/fiscal-declarations.json": MIB, "inputs/native-index.json": 16 * MIB,
    "inputs/source-plan.json": MIB, "inputs/provenance.json": MIB}
_BASE_INPUTS = set(INPUT_CAPS) - {"inputs/provenance.json"}
_PREPARED_ROOT = {"inputs", "packet.json", "review.json", "review.txt", "commit.json"}
_IMPORT_ROOT = {"packet", "supplied-review.json", "ledger.json", "accepted-questions.jsonl",
                "export-map.json", "commit.json"}
_CELL_FIELDS = {"cell_id", "document_id", "pdf_sha256", "physical_page", "pdf_page_label",
    "fiscal_year", "fiscal_quarter", "parser_profile", "pymupdf_version", "page_text_sha256",
    "row_path", "row_literal", "column_number", "column_role", "period_end", "duration_months",
    "amount", "value_literal", "unit_kind", "scale", "currency_literal", "currency_normalization", "bindings"}
_RATIONALE_FIELDS = {"rationale_id", "kind", "artifact_filename", "artifact_sha256",
                     "source_document_ids", "source_locator", "assertion"}
_RATIONALE_KINDS = {"source-column-inventory", "registry-absence", "experiment-capability", "request-contradiction"}
_CODES = {"INVALID_ARGUMENT", "INVALID_JSON", "SCHEMA_MISMATCH", "BUDGET_EXCEEDED", "UNSAFE_PATH",
    "INPUT_CHANGED", "HASH_MISMATCH", "QUESTION_SET_MISMATCH", "INVALID_NATIVE_CELL", "UNMAPPED_PERIOD",
    "INVALID_RATIONALE", "INVALID_DECISION", "IMMUTABLE_FIELD_CHANGED", "UNSUPPORTED_SPLIT",
    "UNREPRESENTABLE_EXPORT", "OUTPUT_EXISTS", "OUTPUT_INCOMPLETE", "OUTPUT_WRITE_FAILED", "PREDECESSOR_MISMATCH"}


class FinancialAdjudicationError(ValueError):
    """A stable bounded diagnostic, deliberately excluding supplied content."""

    def __init__(self, code):
        self.code = code if code in _CODES else "INVALID_ARGUMENT"
        super().__init__(self.code)


def _require(condition, code="SCHEMA_MISMATCH"):
    if not condition:
        raise FinancialAdjudicationError(code)


def _keys(value, names, code="SCHEMA_MISMATCH"):
    _require(type(value) is dict and set(value) == set(names), code)


def _text(value, limit=2000, code="SCHEMA_MISMATCH", *, prose=True):
    _require(type(value) is str and bool(value.strip()) and len(value) <= limit, code)
    _require(all((ord(c) >= 32 and not 127 <= ord(c) <= 159) or (prose and c in "\t\r\n") for c in value), code)
    try:
        value.encode("utf-8", "strict")
    except UnicodeError:
        raise FinancialAdjudicationError(code) from None


def _match(value, pattern, code="SCHEMA_MISMATCH"):
    _require(type(value) is str and re.fullmatch(pattern, value) is not None, code)


def _id(value, code="SCHEMA_MISMATCH"):
    _match(value, r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", code)


def _hash(value, code="SCHEMA_MISMATCH"):
    _match(value, r"[0-9a-f]{64}", code)


def _int(value, low=0, high=2**63 - 1, code="SCHEMA_MISMATCH"):
    _require(type(value) is int and low <= value <= high, code)


def _list(value, maximum, code="SCHEMA_MISMATCH"):
    _require(type(value) is list, code)
    _require(len(value) <= maximum, "BUDGET_EXCEEDED")


def _unique_list(value, maximum, validator, code="SCHEMA_MISMATCH"):
    _list(value, maximum, code)
    for item in value:
        validator(item, code)
    _require(len(set(value)) == len(value), code)


def _date(value, code="SCHEMA_MISMATCH"):
    _match(value, r"[0-9]{4}-[0-9]{2}-[0-9]{2}", code)
    try:
        _require(date.fromisoformat(value).isoformat() == value, code)
    except ValueError:
        raise FinancialAdjudicationError(code) from None


def _utc(value, code="SCHEMA_MISMATCH"):
    _match(value, r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", code)
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise FinancialAdjudicationError(code) from None


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                       allow_nan=False) + "\n").encode("utf-8")


def _sha(body):
    return sha256(body).hexdigest()


def _json(body, cap, code="INVALID_JSON", *, generated=False):
    _require(type(body) is bytes, "INVALID_ARGUMENT")
    _require(len(body) <= cap, "BUDGET_EXCEEDED")
    from .evaluation_inputs import parse_json
    try:
        value = parse_json(body, max_bytes=cap)
    except (ValueError, TypeError, RecursionError, OverflowError):
        raise FinancialAdjudicationError(code) from None
    pending = [(value, 0)]
    while pending:
        item, depth = pending.pop()
        _require(depth <= 24, "BUDGET_EXCEEDED")
        if type(item) is dict:
            _require(len(item) <= 64, "BUDGET_EXCEEDED")
            pending.extend((v, depth + 1) for v in item.values())
        elif type(item) is list:
            _require(len(item) <= 8192, "BUDGET_EXCEEDED")
            pending.extend((v, depth + 1) for v in item)
    if generated:
        _require(_canonical(value) == body, "HASH_MISMATCH")
    return value


def _basename(value, code="UNSAFE_PATH"):
    _match(value, r"[A-Za-z0-9_.-]{1,128}", code)
    _require(value not in (".", "..") and not value.endswith("."), code)
    _require(re.fullmatch(r"(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", value.split(".")[0]) is None, code)


def _relative(value):
    _require(type(value) is str and not value.startswith("/") and "\\" not in value, "UNSAFE_PATH")
    for component in value.split("/"):
        _basename(component)


def _path(value, *, directory=False, missing=False):
    try:
        p = Path(value)
    except (TypeError, ValueError):
        raise FinancialAdjudicationError("INVALID_ARGUMENT") from None
    _require(p.is_absolute() and ".." not in p.parts, "UNSAFE_PATH")
    # A native absolute local path excludes UNC/device namespaces and NTFS
    # alternate streams. Windows trimming/device aliases are rejected before
    # stat rather than being treated as another spelling of an input.
    _require(not str(p).startswith("\\\\"), "UNSAFE_PATH")
    if os.name == "nt":
        for component in p.parts[1:]:
            _require(":" not in component and not component.endswith((".", " ")), "UNSAFE_PATH")
            _require(re.fullmatch(r"(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", component.split(".")[0]) is None, "UNSAFE_PATH")
    for part in (p, *p.parents):
        try:
            component_info = part.lstat()
        except FileNotFoundError:
            _require(missing and part == p, "UNSAFE_PATH")
            continue
        except OSError:
            raise FinancialAdjudicationError("UNSAFE_PATH") from None
        _require(not stat.S_ISLNK(component_info.st_mode), "UNSAFE_PATH")
        if os.name == "nt":
            # No-follow attributes exist on supported Python 3.11; the later
            # Path.is_junction API cannot provide its compatibility fallback.
            attributes = getattr(component_info, "st_file_attributes", None)
            _require(type(attributes) is int and
                     not attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT, "UNSAFE_PATH")
    try:
        if missing:
            _require(not p.exists(), "OUTPUT_EXISTS")
            _path(p.parent, directory=True)
            return p
        info = p.stat()
        _require(info.st_ino != 0 and info.st_dev is not None, "UNSAFE_PATH")
        _require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode), "UNSAFE_PATH")
        if not directory:
            _require(info.st_nlink == 1, "UNSAFE_PATH")
    except OSError:
        raise FinancialAdjudicationError("UNSAFE_PATH") from None
    return p


def _identity(p):
    _path(p, directory=p.is_dir())
    s = p.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_nlink)


def _read(path, cap):
    p = _path(path)
    before = _identity(p)
    _require(before[2] <= cap, "BUDGET_EXCEEDED")
    try:
        with p.open("rb") as handle:
            _require((handle.fileno() >= 0), "UNSAFE_PATH")
            opened = os.fstat(handle.fileno())
            _require((opened.st_dev, opened.st_ino) == before[:2], "INPUT_CHANGED")
            body = handle.read(cap + 1)
        _require(len(body) <= cap, "BUDGET_EXCEEDED")
        _require(_identity(p) == before and len(body) == before[2], "INPUT_CHANGED")
    except OSError:
        raise FinancialAdjudicationError("INPUT_CHANGED") from None
    return body


def _no_alias(paths):
    folded, physical = set(), set()
    for p in paths:
        text = str(p).casefold()
        identity = _identity(p)[:2]
        _require(text not in folded and identity not in physical, "UNSAFE_PATH")
        folded.add(text)
        physical.add(identity)


def _identities(paths):
    return {p: _identity(p) for p in paths}


def _same_identities(expected):
    _require(all(_identity(p) == identity for p, identity in expected.items()), "INPUT_CHANGED")


def _output(output_dir, inputs):
    p = _path(output_dir, missing=True)
    p_text = str(p).casefold()
    for source in inputs:
        s_text = str(source).casefold()
        _require(p_text != s_text and not p_text.startswith(s_text.rstrip("\\/") + os.sep)
                 and not s_text.startswith(p_text.rstrip("\\/") + os.sep), "UNSAFE_PATH")
    return p


def _capture_inputs(paths):
    _no_alias(paths.values())
    _require(sum(_identity(p)[2] for p in paths.values()) <= MAX_INPUT_BYTES, "BUDGET_EXCEEDED")
    result = {name: _read(p, INPUT_CAPS.get(name, 16 * MIB)) for name, p in paths.items()}
    _require(sum(map(len, result.values())) <= MAX_INPUT_BYTES, "BUDGET_EXCEEDED")
    return result


def _inventory(bodies):
    return [{"name": name, "bytes": len(body), "sha256": _sha(body)} for name, body in sorted(bodies.items())]


def _registry(body):
    value = _json(body, MIB)
    _keys(value, {"schema_version", "sources"})
    _require(type(value["schema_version"]) is int and value["schema_version"] == 1)
    _list(value["sources"], 128)
    result, filenames = {}, set()
    for row in value["sources"]:
        _require(type(row) is dict)
        _require(set(row) in ({"document_id", "filename", "label", "sha256", "url"},
            {"document_id", "filename", "label", "sha256", "url", "reporting_period"}))
        _id(row["document_id"])
        _basename(row["filename"])
        _hash(row["sha256"])
        _text(row["label"])
        _text(row["url"], 1000, prose=False)
        _require(row["url"].startswith("https://") and bool(row["url"][8:].split("/")[0]))
        _require(row["document_id"] not in result and row["filename"].casefold() not in filenames)
        result[row["document_id"]] = row
        filenames.add(row["filename"].casefold())
        if "reporting_period" in row:
            period = row["reporting_period"]
            _keys(period, {"end_date", "fiscal_year", "quarter", "reviewed_by", "source_locator"})
            _date(period["end_date"])
            _int(period["fiscal_year"], 1900, 9999)
            if period["quarter"] is not None:
                _int(period["quarter"], 1, 4)
            _text(period["reviewed_by"])
            _text(period["source_locator"], 1000)
    return result


def _declarations(body, registry, registry_hash):
    value = _json(body, MIB)
    _keys(value, {"schema_version", "source_registry_sha256", "reports"})
    _require(type(value["schema_version"]) is int and value["schema_version"] == 1)
    _require(value["source_registry_sha256"] == registry_hash, "HASH_MISMATCH")
    _list(value["reports"], 128)
    result = {}
    for row in value["reports"]:
        _keys(row, {"document_id", "pdf_sha256", "fiscal_year", "fiscal_quarter", "reviewed_by", "source_locator"})
        _id(row["document_id"])
        _hash(row["pdf_sha256"])
        _int(row["fiscal_year"], 1900, 9999)
        if row["fiscal_quarter"] is not None:
            _int(row["fiscal_quarter"], 1, 4)
        _text(row["reviewed_by"])
        _text(row["source_locator"], 1000)
        doc = row["document_id"]
        _require(doc in registry and doc not in result)
        _require(row["pdf_sha256"] == registry[doc]["sha256"], "HASH_MISMATCH")
        period = registry[doc].get("reporting_period")
        if period:
            _require((row["fiscal_year"], row["fiscal_quarter"]) == (period["fiscal_year"], period["quarter"]), "INVALID_NATIVE_CELL")
        result[doc] = row
    _require(set(result) == set(registry))
    return result


def _index(body, registry, declarations):
    value = _json(body, 16 * MIB)
    _keys(value, {"reports", "cells", "omissions"})
    for key, cap in (("reports", 128), ("cells", 8192), ("omissions", 8192)):
        _list(value[key], cap)
    reports = {}
    for report in value["reports"]:
        _require(type(report) is list and len(report) == 4, "INVALID_NATIVE_CELL")
        doc, pdf, year, quarter = report
        _id(doc, "INVALID_NATIVE_CELL")
        _hash(pdf, "INVALID_NATIVE_CELL")
        _int(year, 1900, 9999, "INVALID_NATIVE_CELL")
        if quarter is not None:
            _int(quarter, 1, 4, "INVALID_NATIVE_CELL")
        _require(doc not in reports, "INVALID_NATIVE_CELL")
        reports[doc] = report
    for row in value["omissions"]:
        _keys(row, {"document_id", "physical_page", "row_literal", "reason"})
        _id(row["document_id"])
        if row["physical_page"] is not None:
            _int(row["physical_page"], 1)
        if row["row_literal"] is not None:
            _text(row["row_literal"], 1000)
        _text(row["reason"])
    # Unselected cell payloads remain opaque bounded candidate records. Only
    # IDs are indexed; duplicate identities cannot be silently selected.
    cells = {}
    for cell in value["cells"]:
        if type(cell) is dict and type(cell.get("cell_id")) is str:
            cells.setdefault(cell["cell_id"], []).append(cell)
    return reports, cells


def _native(cell, registry, declarations, reports):
    code = "INVALID_NATIVE_CELL"
    _keys(cell, _CELL_FIELDS, code)
    for name in ("cell_id", "pdf_sha256", "page_text_sha256"):
        _hash(cell[name], code)
    _id(cell["document_id"], code)
    _int(cell["physical_page"], 1, code=code)
    if cell["pdf_page_label"] is not None:
        _text(cell["pdf_page_label"], 1000, code)
    _int(cell["fiscal_year"], 1900, 9999, code)
    if cell["fiscal_quarter"] is not None:
        _int(cell["fiscal_quarter"], 1, 4, code)
    _text(cell["parser_profile"], 1000, code)
    _require(cell["parser_profile"] in PROFILES, "UNMAPPED_PERIOD")
    kind = PROFILES[cell["parser_profile"]]
    if kind == "fiscal_year":
        _require(cell["duration_months"] is None and cell["fiscal_quarter"] is None, code)
    else:
        _int(cell["duration_months"], 1, 12, code)
        _int(cell["fiscal_quarter"], 1, 4, code)
    for name in ("pymupdf_version", "row_literal", "value_literal"):
        _text(cell[name], 1000, code)
    _match(cell["row_path"], r"[a-z][a-z0-9_]{0,63}/[a-z0-9]+(?:_[a-z0-9]+)*", code)
    _int(cell["column_number"], 1, 16, code)
    _require(cell["column_role"] in ("current", "prior_comparison"), code)
    _date(cell["period_end"], code)
    _match(cell["amount"], r"-?(0|[1-9][0-9]*)(\.[0-9]+)?", code)
    _require(len(cell["amount"]) <= 64 and len(Decimal(cell["amount"]).as_tuple().digits) <= 28, code)
    _match(cell["scale"], r"[1-9][0-9]{0,31}", code)
    unit = cell["unit_kind"]
    _require(unit in ("monetary", "per_share", "count") and cell["row_path"].split("/")[0] == unit, code)
    _require(unit != "per_share" or cell["scale"] == "1", code)
    if unit == "count":
        _require(cell["currency_literal"] is None and cell["currency_normalization"] == "not_applicable", code)
    else:
        _require(cell["currency_literal"] == "$" and cell["currency_normalization"] == "dollar-symbol;ISO-currency-unverified", code)
    _list(cell["bindings"], 16, code)
    spans = {}
    for pair in cell["bindings"]:
        _require(type(pair) is list and len(pair) == 2, code)
        name, span = pair
        _require(type(name) is str and name in ("statement", "unit", "row", "date", "duration", "value", "date_year", "section", "currency") and name not in spans, code)
        _keys(span, {"start", "end", "literal", "bbox"}, code)
        _int(span["start"], code=code)
        _int(span["end"], code=code)
        _text(span["literal"], 1000, code)
        _require(span["end"] > span["start"] and span["end"] - span["start"] == len(span["literal"]), code)
        box = span["bbox"]
        _require(type(box) is list and len(box) == 4 and all(type(n) in (int, float) and math.isfinite(n) and n >= 0 for n in box), code)
        _require(box[0] < box[2] and box[1] < box[3], code)
        spans[name] = span
    _require({"statement", "unit", "row", "date", "duration", "value"} <= set(spans), code)
    _require(spans["row"]["literal"] == cell["row_literal"] and spans["value"]["literal"] == cell["value_literal"], code)
    if unit != "count":
        _require("currency" in spans and spans["currency"]["literal"] == "$", code)
    else:
        _require("currency" not in spans, code)
    if unit != "monetary":
        _require("section" in spans, code)
    value = cell["value_literal"]
    negative = value.startswith("(") and value.endswith(")")
    unsigned = value[1:-1] if negative else value
    _match(unsigned, r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?", code)
    exact = ("-" if negative else "") + unsigned.replace(",", "")
    _require(exact == cell["amount"] and (unit == "per_share" or "." not in exact), code)
    if kind == "fiscal_year":
        _require(spans["duration"]["literal"] == "Year Ended", code)
    else:
        names = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine", 10: "Ten", 11: "Eleven", 12: "Twelve"}
        _require(spans["duration"]["literal"].casefold() == f'{names[cell["duration_months"]]} Months Ended'.casefold(), code)
    months = {name: i for i, name in enumerate(("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1)}
    match = re.fullmatch(r"([A-Za-z]{3}) ([0-9]{1,2})(?:, ([0-9]{4}))?", spans["date"]["literal"])
    _require(match is not None and match[1] in months, code)
    year = match[3]
    if year is None:
        _require("date_year" in spans, code)
        year = spans["date_year"]["literal"]
    _match(year, r"[0-9]{4}", code)
    try:
        _require(date(int(year), months[match[1]], int(match[2])).isoformat() == cell["period_end"], code)
    except ValueError:
        raise FinancialAdjudicationError(code) from None
    doc = cell["document_id"]
    _require(doc in registry and doc in declarations and doc in reports, code)
    declared = declarations[doc]
    wanted = [doc, cell["pdf_sha256"], cell["fiscal_year"], cell["fiscal_quarter"]]
    _require(reports[doc] == wanted and [doc, declared["pdf_sha256"], declared["fiscal_year"], declared["fiscal_quarter"]] == wanted, code)
    _require(cell["pdf_sha256"] == registry[doc]["sha256"], code)
    identity = {key: value for key, value in cell.items() if key != "cell_id"}
    _require(_sha(_canonical(identity)[:-1]) == cell["cell_id"], code)
    return {"native_cell_id": cell["cell_id"], "native_cell_sha256": _sha(_canonical(cell)),
        "native_cell": deepcopy(cell), "period_kind": kind, "statement_literal": spans["statement"]["literal"],
        "candidate_status": "unadjudicated_candidate", "span_replay": "not_performed"}


def _exposure(value):
    _keys(value, {"purpose", "development_exposed", "frozen_on", "registration_note"})
    _require(value["purpose"] == "development" and value["development_exposed"] is True, "UNSUPPORTED_SPLIT")
    if value["frozen_on"] is not None:
        _date(value["frozen_on"])
    _text(value["registration_note"])


def _questions(body):
    from .evaluation_inputs import parse_questions
    _require(len(body) <= MIB, "BUDGET_EXCEEDED")
    try:
        parsed = parse_questions(body)
    except (ValueError, TypeError, RecursionError):
        raise FinancialAdjudicationError("SCHEMA_MISMATCH") from None
    _require(len(parsed) <= 256, "BUDGET_EXCEEDED")
    raw = []
    for physical in body.split(b"\n"):
        line = physical[:-1] if physical.endswith(b"\r") else physical
        if not line.strip():
            continue
        _require(len(line) <= 65536, "BUDGET_EXCEEDED")
        row = _json(line, 65536)
        _id(row["question_id"])
        _text(row["query"], 500)
        if row.get("evaluation_usage") is not None:
            _exposure(row["evaluation_usage"])
        raw.append((row, line))
    _require(len(raw) == len(parsed), "QUESTION_SET_MISMATCH")
    return raw


def _plan(body, bodies, questions):
    value = _json(body, MIB)
    _keys(value, {"schema_version", "kind", "questions_sha256", "registry_sha256", "fiscal_declarations_sha256", "native_index_sha256", "provenance_sha256", "supersedes_packet_sha256", "rows", "rationales"})
    _require(type(value["schema_version"]) is int and value["schema_version"] == 1 and value["kind"] == "financial-source-plan")
    for key, name in (("questions_sha256", "questions.jsonl"), ("registry_sha256", "registry.json"),
        ("fiscal_declarations_sha256", "fiscal-declarations.json"), ("native_index_sha256", "native-index.json")):
        _hash(value[key])
        _require(value[key] == _sha(bodies[f"inputs/{name}"]), "HASH_MISMATCH")
    provenance = bodies.get("inputs/provenance.json")
    _require(value["provenance_sha256"] == (_sha(provenance) if provenance is not None else None), "HASH_MISMATCH")
    if value["supersedes_packet_sha256"] is not None:
        _hash(value["supersedes_packet_sha256"])
    _list(value["rows"], 256)
    _require(len(value["rows"]) == len(questions), "QUESTION_SET_MISMATCH")
    refs, cellrefs = set(), set()
    for row, (question, _) in zip(value["rows"], questions):
        _keys(row, {"question_id", "query_sha256", "exposure", "proposed_outcome", "candidate_cell_ids", "rationale_ids"})
        _require(row["question_id"] == question["question_id"] and row["query_sha256"] == _sha(question["query"].encode()), "QUESTION_SET_MISMATCH")
        _exposure(row["exposure"])
        if question.get("evaluation_usage") is None:
            _require(row["exposure"]["frozen_on"] is None, "UNSUPPORTED_SPLIT")
        else:
            _require(_canonical(row["exposure"]) == _canonical(question["evaluation_usage"]), "UNSUPPORTED_SPLIT")
        _unique_list(row["candidate_cell_ids"], 16, _hash)
        _unique_list(row["rationale_ids"], 16, _id)
        proposed = row["proposed_outcome"]
        _require(proposed in (*OUTCOMES, "unresolved"))
        if proposed == "evidence":
            _require(bool(row["candidate_cell_ids"]) and not row["rationale_ids"])
        elif proposed == "unresolved":
            _require(not row["candidate_cell_ids"] and not row["rationale_ids"])
        else:
            _require(not row["candidate_cell_ids"] and bool(row["rationale_ids"]), "INVALID_RATIONALE")
        refs.update(row["rationale_ids"])
        cellrefs.update(row["candidate_cell_ids"])
    _require(len(cellrefs) <= 1024, "BUDGET_EXCEEDED")
    _list(value["rationales"], 4096)
    descriptors, names = {}, set()
    for descriptor in value["rationales"]:
        _keys(descriptor, _RATIONALE_FIELDS, "INVALID_RATIONALE")
        _id(descriptor["rationale_id"], "INVALID_RATIONALE")
        _require(descriptor["rationale_id"] not in descriptors, "INVALID_RATIONALE")
        _require(descriptor["kind"] in _RATIONALE_KINDS, "INVALID_RATIONALE")
        _basename(descriptor["artifact_filename"])
        _require(descriptor["artifact_filename"].casefold() not in names, "INVALID_RATIONALE")
        names.add(descriptor["artifact_filename"].casefold())
        _hash(descriptor["artifact_sha256"], "INVALID_RATIONALE")
        _unique_list(descriptor["source_document_ids"], 16, _id, "INVALID_RATIONALE")
        _text(descriptor["source_locator"], 1000, "INVALID_RATIONALE")
        _text(descriptor["assertion"], 2000, "INVALID_RATIONALE")
        descriptors[descriptor["rationale_id"]] = descriptor
    _require(set(descriptors) == refs, "INVALID_RATIONALE")
    return value, descriptors


def _rationale(descriptor, body, query_hashes, registry, registry_hash):
    code = "INVALID_RATIONALE"
    _require(_sha(body) == descriptor["artifact_sha256"], code)
    value = _json(body, 16 * MIB, code)
    _keys(value, {"schema_version", "kind", "registry_sha256", "query_sha256", "source_document_ids", "source_locator", "assertion", "basis"}, code)
    _require(type(value["schema_version"]) is int and value["schema_version"] == 1, code)
    for key in ("kind", "source_document_ids", "source_locator", "assertion"):
        _require(_canonical(value[key]) == _canonical(descriptor[key]), code)
    _require(value["registry_sha256"] == registry_hash and query_hashes == {value["query_sha256"]}, code)
    _require(set(value["source_document_ids"]) <= set(registry), code)
    kind, basis, docs = value["kind"], value["basis"], value["source_document_ids"]
    if kind == "registry-absence":
        _keys(basis, {"absent_document_id"}, code)
        _id(basis["absent_document_id"], code)
        _require(not docs and basis["absent_document_id"] not in registry, code)
    elif kind == "request-contradiction":
        _keys(basis, {"conflicting_terms"}, code)
        _require(not docs and type(basis["conflicting_terms"]) is list and len(basis["conflicting_terms"]) == 2, code)
        for term in basis["conflicting_terms"]:
            _text(term, 2000, code)
        _require(basis["conflicting_terms"][0] != basis["conflicting_terms"][1], code)
    elif kind == "experiment-capability":
        _keys(basis, {"capability_id", "description"}, code)
        _require(not docs, code)
        _id(basis["capability_id"], code)
        _text(basis["description"], 2000, code)
    else:
        _keys(basis, {"source_pdf_sha256s", "columns"}, code)
        _require(bool(docs), code)
        _require(basis["source_pdf_sha256s"] == [registry[doc]["sha256"] for doc in docs], code)
        _list(basis["columns"], 64, code)
        _require(bool(basis["columns"]), code)
        for column in basis["columns"]:
            _text(column, 1000, code)
    return value


def _provenance(body, questions, registry):
    if body is None:
        return []
    value = _json(body, MIB)
    _keys(value, {"rows"})
    _list(value["rows"], 4096)
    result, seen = [], set()
    question_ids = {row[0]["question_id"] for row in questions}
    for row in value["rows"]:
        _keys(row, {"document_id", "extracted_page_text_sha256", "filename", "method", "page_label_scope", "pdf_page_one_based", "question_id", "source_pdf_sha256", "spatial_table_or_human_adjudication"})
        _id(row["question_id"])
        _id(row["document_id"])
        _hash(row["source_pdf_sha256"])
        _hash(row["extracted_page_text_sha256"])
        _basename(row["filename"])
        _text(row["method"])
        _text(row["page_label_scope"])
        _int(row["pdf_page_one_based"], 1)
        _require(type(row["spatial_table_or_human_adjudication"]) is bool)
        doc = row["document_id"]
        _require(row["question_id"] in question_ids and doc in registry)
        _require(row["filename"] == registry[doc]["filename"] and row["source_pdf_sha256"] == registry[doc]["sha256"], "HASH_MISMATCH")
        identity = (row["question_id"], doc, row["pdf_page_one_based"])
        _require(identity not in seen)
        seen.add(identity)
        result.append(row)
    return result


def _derive_packet(bodies, *, created_at_utc, packet_id, pdf_manifest=None):
    _utc(created_at_utc)
    _id(packet_id)
    _require(_BASE_INPUTS <= set(bodies), "OUTPUT_INCOMPLETE")
    _require(sum(map(len, bodies.values())) <= MAX_INPUT_BYTES, "BUDGET_EXCEEDED")
    for name, body in bodies.items():
        _relative(name)
        _require(name in INPUT_CAPS or name.startswith("inputs/rationales/"), "SCHEMA_MISMATCH")
        _require(len(body) <= INPUT_CAPS.get(name, 16 * MIB), "BUDGET_EXCEEDED")
    questions = _questions(bodies["inputs/questions.jsonl"])
    registry = _registry(bodies["inputs/registry.json"])
    declarations = _declarations(bodies["inputs/fiscal-declarations.json"], registry, _sha(bodies["inputs/registry.json"]))
    reports, cells = _index(bodies["inputs/native-index.json"], registry, declarations)
    plan, descriptors = _plan(bodies["inputs/source-plan.json"], bodies, questions)
    rationale_names = {f'inputs/rationales/{r["artifact_filename"]}' for r in descriptors.values()}
    _require(set(bodies) == _BASE_INPUTS | ({"inputs/provenance.json"} if "inputs/provenance.json" in bodies else set()) | rationale_names)
    for rationale_id, descriptor in descriptors.items():
        hashes = {row["query_sha256"] for row in plan["rows"] if rationale_id in row["rationale_ids"]}
        _rationale(descriptor, bodies[f'inputs/rationales/{descriptor["artifact_filename"]}'], hashes, registry, plan["registry_sha256"])
    provenance = _provenance(bodies.get("inputs/provenance.json"), questions, registry)
    rows, documents = [], set()
    for proposal, (question, raw) in zip(plan["rows"], questions):
        candidates = []
        for cell_id in proposal["candidate_cell_ids"]:
            _require(cell_id in cells and len(cells[cell_id]) == 1, "INVALID_NATIVE_CELL")
            candidate = _native(cells[cell_id][0], registry, declarations, reports)
            candidates.append(candidate)
            documents.add(candidate["native_cell"]["document_id"])
        rationales = [deepcopy(descriptors[r]) for r in proposal["rationale_ids"]]
        for rationale in rationales:
            documents.update(rationale["source_document_ids"])
        anchors = []
        for anchor in provenance:
            if anchor["question_id"] != question["question_id"]:
                continue
            matches = any((c["native_cell"]["document_id"], c["native_cell"]["physical_page"], c["native_cell"]["pdf_sha256"]) == (anchor["document_id"], anchor["pdf_page_one_based"], anchor["source_pdf_sha256"]) for c in candidates)
            original_pairs = zip(question.get("evidence_document_ids", []), question["evidence_pages"])
            _require(matches or (anchor["document_id"], anchor["pdf_page_one_based"]) in original_pairs, "QUESTION_SET_MISMATCH")
            anchors.append(deepcopy(anchor))
        warnings = []
        if anchors and candidates:
            warnings.append("TEXT_REPRESENTATIONS_NOT_MAPPED")
        if anchors:
            warnings.append("NONEXHAUSTIVE_PAGE_ANCHORS")
        if any(c["native_cell"]["pdf_page_label"] is None for c in candidates):
            warnings.append("PRINTED_PAGE_LABEL_UNKNOWN")
        if any(c["native_cell"]["currency_literal"] == "$" for c in candidates):
            warnings.append("ISO_CURRENCY_UNVERIFIED")
        rows.append({"question_id": question["question_id"], "query": question["query"],
            "query_sha256": proposal["query_sha256"], "original_question_row_utf8": raw.decode("utf-8"),
            "original_question_row_sha256": _sha(raw), "exposure": deepcopy(proposal["exposure"]),
            "proposed_outcome": proposal["proposed_outcome"], "source_candidates": candidates,
            "rationales": rationales, "page_provenance": anchors, "warnings": warnings})
    if pdf_manifest is not None:
        _list(pdf_manifest, 128)
        _require(len(pdf_manifest) == len(documents))
        for entry, doc in zip(pdf_manifest, sorted(documents)):
            _keys(entry, {"document_id", "filename", "bytes", "sha256"})
            _require(entry["document_id"] == doc and entry["filename"] == registry[doc]["filename"] and entry["sha256"] == registry[doc]["sha256"], "HASH_MISMATCH")
            _int(entry["bytes"], 0, MAX_PDF_BYTES)
        _require(sum(e["bytes"] for e in pdf_manifest) <= MAX_TOTAL_PDF_BYTES, "BUDGET_EXCEEDED")
    packet = {"schema_version": 1, "kind": "financial-adjudication-packet", "packet_id": packet_id,
        "created_at_utc": created_at_utc, "supersedes_packet_sha256": plan["supersedes_packet_sha256"],
        "input_manifest": _inventory(bodies), "pdf_manifest": pdf_manifest or [], "rows": rows, "limits": dict(LIMITS)}
    return packet, registry, documents


def _pdfs(source_dir, registry, documents, extra_paths=()):
    source = _path(source_dir, directory=True)
    paths = [_path(source / registry[doc]["filename"]) for doc in sorted(documents)]
    _no_alias([*extra_paths, *paths])
    sizes = [_identity(p)[2] for p in paths]
    _require(all(size <= MAX_PDF_BYTES for size in sizes) and sum(sizes) <= MAX_TOTAL_PDF_BYTES, "BUDGET_EXCEEDED")
    manifest = []
    total = 0
    for doc, p in zip(sorted(documents), paths):
        before = _identity(p)
        h, count = sha256(), 0
        try:
            with p.open("rb") as handle:
                s = os.fstat(handle.fileno())
                _require((s.st_dev, s.st_ino) == before[:2], "INPUT_CHANGED")
                while True:
                    block = handle.read(MIB)
                    if not block:
                        break
                    count += len(block)
                    total += len(block)
                    _require(count <= MAX_PDF_BYTES and total <= MAX_TOTAL_PDF_BYTES, "BUDGET_EXCEEDED")
                    h.update(block)
            _require(_identity(p) == before and count == before[2], "INPUT_CHANGED")
        except OSError:
            raise FinancialAdjudicationError("INPUT_CHANGED") from None
        _require(h.hexdigest() == registry[doc]["sha256"], "HASH_MISMATCH")
        manifest.append({"document_id": doc, "filename": registry[doc]["filename"], "bytes": count, "sha256": h.hexdigest()})
    return manifest


def _blank_review(packet):
    return {"schema_version": 1, "kind": "financial-source-review", "packet_sha256": _sha(_canonical(packet)),
        "rows": [{"question_id": row["question_id"], "query_sha256": row["query_sha256"], "decision": None} for row in packet["rows"]]}


def _review_text(packet, registry, source_dir):
    # The single JSON string stores a locator, not an instruction or authority.
    # Loaders re-render the complete text without opening that external path.
    lines = ["Local source directory: " + json.dumps(str(source_dir), ensure_ascii=False),
        "Financial source review — machine review.json is authoritative.",
        "DEVELOPMENT EXPOSED. No source truth, identity, independence or human gold is certified.",
        "Edit only decision in a copied review.json. Null = unreviewed; verdict = accept|reject|dispute|defer.",
        "Decision fields: verdict, outcome, selected_cell_ids, reviewed_rationale_ids, checks, reviewer, inspection, note.",
        "Checks: " + ", ".join(CHECKS) + ". Use JSON true/false/null, never 0/1.",
        "Reviewer: display_name, reviewer_kind(human_attested|assistant|unknown), identity_assurance=operator_attested_unverified, relationship(development_participant|independent_attested|unknown), process, authority_locator(null allowed).",
        "Inspection: method(original_pdf_visual|original_pdf_text|registry_and_capability|other), inspected_sha256s, source_locator, source_check, reviewed_at_utc(YYYY-MM-DDTHH:MM:SSZ).",
        "Accept evidence: one listed cell, eight positive checks true, negative_basis null; include PDF and complete-cell hashes; original PDF inspection required.",
        "Accept negative: no cells, all rationale IDs, question_matches_task/source_identity/locator/negative_basis true, other checks null; include rationale and registry/plan hashes and any declared PDFs.",
        "Reject/dispute/defer: outcome null, both selection arrays empty, all nullable checks retained; explain in note. Strings are supplied assertions."]
    for row in packet["rows"]:
        lines.extend(["", row["question_id"], "Exact query: " + row["query"], "Query SHA-256: " + row["query_sha256"],
            "Proposal: " + row["proposed_outcome"], "Warnings: " + ", ".join(row["warnings"])])
        for candidate in row["source_candidates"]:
            cell = candidate["native_cell"]
            src = registry[cell["document_id"]]
            lines.extend(["PDF local: " + str(Path(source_dir) / src["filename"]), "PDF HTTPS descriptor: " + src["url"],
                "Physical page: " + str(cell["physical_page"]) + "; printed page label: " + (json.dumps(cell["pdf_page_label"], ensure_ascii=False) if cell["pdf_page_label"] is not None else "UNKNOWN (null)"),
                "Unadjudicated native candidate: " + _canonical(candidate).decode().rstrip("\n")])
        for rationale in row["rationales"]:
            lines.append("Rationale: " + _canonical(rationale).decode().rstrip("\n"))
            for doc in rationale["source_document_ids"]:
                lines.extend(["PDF local: " + str(Path(source_dir) / registry[doc]["filename"]), "PDF HTTPS descriptor: " + registry[doc]["url"]])
    return ("\n".join(lines) + "\n").encode("utf-8")


def _decision(value, row, packet):
    if value is None:
        return "unreviewed"
    code = "INVALID_DECISION"
    _keys(value, {"verdict", "outcome", "selected_cell_ids", "reviewed_rationale_ids", "checks", "reviewer", "inspection", "note"}, code)
    _require(value["verdict"] in ("accept", "reject", "dispute", "defer"), code)
    _require(value["outcome"] is None or value["outcome"] in OUTCOMES, code)
    _unique_list(value["selected_cell_ids"], 16, _hash, code)
    _unique_list(value["reviewed_rationale_ids"], 16, _id, code)
    _keys(value["checks"], CHECKS, code)
    _require(all(v is None or type(v) is bool for v in value["checks"].values()), code)
    reviewer = value["reviewer"]
    _keys(reviewer, {"display_name", "reviewer_kind", "identity_assurance", "relationship", "process", "authority_locator"}, code)
    _text(reviewer["display_name"], 128, code)
    _require(reviewer["reviewer_kind"] in ("human_attested", "assistant", "unknown"), code)
    _require(reviewer["identity_assurance"] == "operator_attested_unverified", code)
    _require(reviewer["relationship"] in ("development_participant", "independent_attested", "unknown"), code)
    _text(reviewer["process"], 2000, code)
    if reviewer["authority_locator"] is not None:
        _text(reviewer["authority_locator"], 1000, code)
    inspection = value["inspection"]
    _keys(inspection, {"method", "inspected_sha256s", "source_locator", "source_check", "reviewed_at_utc"}, code)
    _require(inspection["method"] in ("original_pdf_visual", "original_pdf_text", "registry_and_capability", "other"), code)
    _unique_list(inspection["inspected_sha256s"], 2048, _hash, code)
    _require(bool(inspection["inspected_sha256s"]), code)
    allowed = {i["sha256"] for i in packet["input_manifest"] + packet["pdf_manifest"]}
    allowed.update(c["native_cell_sha256"] for r in packet["rows"] for c in r["source_candidates"])
    allowed.update(r["artifact_sha256"] for row_ in packet["rows"] for r in row_["rationales"])
    inspected = set(inspection["inspected_sha256s"])
    _require(inspected <= allowed, code)
    _text(inspection["source_locator"], 1000, code)
    _text(inspection["source_check"], 2000, code)
    _utc(inspection["reviewed_at_utc"], code)
    _text(value["note"], 2000, code)
    if value["verdict"] != "accept":
        _require(value["outcome"] is None and not value["selected_cell_ids"] and not value["reviewed_rationale_ids"], code)
        return {"reject": "rejected", "dispute": "disputed", "defer": "deferred"}[value["verdict"]]
    _require(value["outcome"] == row["proposed_outcome"] and value["outcome"] in OUTCOMES, code)
    checks = value["checks"]
    if value["outcome"] == "evidence":
        _require(len(value["selected_cell_ids"]) <= 1, "UNREPRESENTABLE_EXPORT")
        _require(len(value["selected_cell_ids"]) == 1 and not value["reviewed_rationale_ids"], code)
        selected = [c for c in row["source_candidates"] if c["native_cell_id"] == value["selected_cell_ids"][0]]
        _require(len(selected) == 1, code)
        _require(all(checks[k] is True for k in CHECKS if k != "negative_basis") and checks["negative_basis"] is None, code)
        _require(inspection["method"] in ("original_pdf_visual", "original_pdf_text"), code)
        _require({selected[0]["native_cell_sha256"], selected[0]["native_cell"]["pdf_sha256"]} <= inspected, code)
    else:
        _require(not value["selected_cell_ids"], code)
        _require(set(value["reviewed_rationale_ids"]) == {r["rationale_id"] for r in row["rationales"]} and bool(row["rationales"]), code)
        required = {"question_matches_task", "source_identity", "locator", "negative_basis"}
        _require(all(checks[k] is True if k in required else checks[k] is None for k in CHECKS), code)
        required_hashes = {r["artifact_sha256"] for r in row["rationales"]}
        required_hashes.update(i["sha256"] for i in packet["input_manifest"] if i["name"] in ("inputs/registry.json", "inputs/source-plan.json"))
        documents = {doc for r in row["rationales"] for doc in r["source_document_ids"]}
        if documents:
            _require(inspection["method"] in ("original_pdf_visual", "original_pdf_text"), code)
            required_hashes.update(p["sha256"] for p in packet["pdf_manifest"] if p["document_id"] in documents)
        _require(required_hashes <= inspected, code)
    return "accepted"


def _summary(rows):
    states = {key: 0 for key in STATES}
    outcomes = {key: 0 for key in OUTCOMES}
    checks = {key: {"true": 0, "false": 0, "null": 0} for key in CHECKS}
    kinds = {key: 0 for key in ("human_attested", "assistant", "unknown")}
    for row in rows:
        states[row["state"]] += 1
        d = row["decision"]
        if row["state"] == "accepted":
            outcomes[d["outcome"]] += 1
        if d is not None:
            kinds[d["reviewer"]["reviewer_kind"]] += 1
            for key in CHECKS:
                checks[key]["null" if d["checks"][key] is None else "true" if d["checks"][key] else "false"] += 1
    return {"rows": len(rows), "states": states, "accepted_outcomes": outcomes, "checks": checks,
        "supplied_reviewer_kinds": kinds, "accepted_yield": states["accepted"] / len(rows) if rows else None}


def _review_rows(review, packet):
    _keys(review, {"schema_version", "kind", "packet_sha256", "rows"}, "IMMUTABLE_FIELD_CHANGED")
    _list(review["rows"], 256, "IMMUTABLE_FIELD_CHANGED")
    normalized = deepcopy(review)
    for row in normalized["rows"]:
        _keys(row, {"question_id", "query_sha256", "decision"}, "IMMUTABLE_FIELD_CHANGED")
        row["decision"] = None
    _require(_canonical(normalized) == _canonical(_blank_review(packet)), "IMMUTABLE_FIELD_CHANGED")
    result = []
    for supplied, row in zip(review["rows"], packet["rows"]):
        state = _decision(supplied["decision"], row, packet)
        result.append({"question_id": row["question_id"], "query_sha256": row["query_sha256"],
            "original_question_row_sha256": row["original_question_row_sha256"], "exposure": deepcopy(row["exposure"]),
            "state": state, "decision": deepcopy(supplied["decision"])})
    return result


def _ledger(packet, prepared_commit_hash, review_body, imported_at_utc, predecessor):
    _utc(imported_at_utc)
    _hash(prepared_commit_hash)
    if predecessor is not None:
        _keys(predecessor, {"commit_sha256", "ledger_sha256"}, "PREDECESSOR_MISMATCH")
        for value in predecessor.values():
            _hash(value, "PREDECESSOR_MISMATCH")
    review = _json(review_body, 32 * MIB)
    rows = _review_rows(review, packet)
    return {"schema_version": 1, "kind": "imported-financial-source-review",
        "packet_sha256": _sha(_canonical(packet)), "prepared_commit_sha256": prepared_commit_hash,
        "raw_review_sha256": _sha(review_body), "predecessor": predecessor,
        "imported_at_utc": imported_at_utc, "rows": rows, "summary": _summary(rows),
        "limits": {**LIMITS, "human_gold_status": "not_assessed"}}


def _export(packet, ledger):
    rows, mapping = [], []
    ledger_hash = _sha(_canonical(ledger))
    for index, (proposal, row) in enumerate(zip(packet["rows"], ledger["rows"])):
        if row["state"] != "accepted":
            continue
        original = _json(proposal["original_question_row_utf8"].encode(), 65536)
        decision = row["decision"]
        evidence = decision["outcome"] == "evidence"
        export = {"question_id": row["question_id"], "query": proposal["query"], "answerable": evidence,
            "evidence_pages": [], "evidence_document_ids": [], "expected_answer": None,
            "attribution_ground_truth": deepcopy(original.get("attribution_ground_truth")),
            "financial_ground_truth": None, "evaluation_usage": deepcopy(row["exposure"])}
        if evidence:
            candidate = next(c for c in proposal["source_candidates"] if c["native_cell_id"] == decision["selected_cell_ids"][0])
            cell = candidate["native_cell"]
            export["evidence_pages"] = [cell["physical_page"]]
            export["evidence_document_ids"] = [cell["document_id"]]
            export["financial_ground_truth"] = {"document_id": cell["document_id"],
                "statement": candidate["statement_literal"], "metric": cell["row_path"],
                "period": _canonical({"duration_months": cell["duration_months"], "period_end": cell["period_end"], "period_kind": candidate["period_kind"]})[:-1].decode(),
                "unit": _canonical({key: cell[key] for key in ("currency_literal", "currency_normalization", "scale", "unit_kind")})[:-1].decode(),
                "value": cell["amount"], "source_locator": f'financial-ledger:{ledger_hash}#{row["question_id"]}',
                "reviewer": decision["reviewer"]["display_name"], "source_check": decision["inspection"]["source_check"]}
        body = _canonical(export)
        mapping.append({"question_id": row["question_id"], "ledger_row_index": index,
            "export_line_index": len(rows), "export_row_sha256": _sha(body[:-1])})
        rows.append(body)
    body = b"".join(rows)
    _require(len(body) <= MIB, "UNREPRESENTABLE_EXPORT")
    from .evaluation_inputs import parse_questions
    try:
        parsed = parse_questions(body)
    except (ValueError, TypeError):
        raise FinancialAdjudicationError("UNREPRESENTABLE_EXPORT") from None
    _require(len(parsed) == len(rows) and [q.question_id for q in parsed] == [r["question_id"] for r in mapping], "UNREPRESENTABLE_EXPORT")
    return body, {"schema_version": 1, "kind": "financial-question-export-map", "ledger_sha256": ledger_hash,
        "accepted_questions_sha256": _sha(body), "rows": mapping}


def _graph_read(directory, *, identity_snapshot=None):
    root = _path(directory, directory=True)
    result, paths, count, size = {}, [], 0, 0
    captured = {}
    def bounded_entries(folder):
        try:
            with os.scandir(folder) as iterator:
                entries = []
                for entry in iterator:
                    _require(len(entries) < MAX_GRAPH_FILES + 4, "BUDGET_EXCEEDED")
                    entries.append(entry)
                return entries
        except OSError:
            raise FinancialAdjudicationError("OUTPUT_INCOMPLETE") from None
    def directory_entries(folder, prefix, allowed, child_kinds, entries=None):
        nonlocal count, size
        entries = bounded_entries(folder) if entries is None else entries
        captured[folder] = _identity(folder)[:2]
        for entry in entries:
            name = entry.name
            _basename(name)
            _require(allowed is None or name in allowed, "OUTPUT_INCOMPLETE")
            p = Path(entry.path)
            relative = prefix + name
            if name in child_kinds:
                _path(p, directory=True)
                kind = child_kinds[name]
                if kind == "packet":
                    directory_entries(p, relative + "/", _PREPARED_ROOT, {"inputs": "inputs"})
                elif kind == "inputs":
                    directory_entries(p, relative + "/", {n.split("/")[-1] for n in INPUT_CAPS} | {"rationales"}, {"rationales": "rationales"})
                else:
                    directory_entries(p, relative + "/", None, {})
            else:
                _path(p)
                count += 1
                size += _identity(p)[2]
                _require(count <= MAX_GRAPH_FILES and size <= MAX_GRAPH_BYTES, "BUDGET_EXCEEDED")
                paths.append(p)
                cap = MIB if relative.endswith("questions.jsonl") else 16 * MIB if "/rationales/" in relative or relative.endswith("native-index.json") else 32 * MIB
                captured[p] = _identity(p)
                result[relative] = _read(p, cap)
                _require(_identity(p) == captured[p], "INPUT_CHANGED")
    entries = bounded_entries(root)
    names = {entry.name for entry in entries}
    if "packet" in names:
        directory_entries(root, "", _IMPORT_ROOT, {"packet": "packet"}, entries)
    else:
        directory_entries(root, "", _PREPARED_ROOT, {"inputs": "inputs"}, entries)
    _no_alias(paths)
    _require(sum(map(len, result.values())) <= MAX_GRAPH_BYTES, "BUDGET_EXCEEDED")
    for p, identity in captured.items():
        _require((_identity(p)[:2] if len(identity) == 2 else _identity(p)) == identity, "INPUT_CHANGED")
    if identity_snapshot is not None:
        if identity_snapshot:
            _require(identity_snapshot == captured, "INPUT_CHANGED")
        else:
            identity_snapshot.update(captured)
    return result


def _validate_commit(bodies, kind):
    _require("commit.json" in bodies, "OUTPUT_INCOMPLETE")
    value = _json(bodies["commit.json"], 32 * MIB, generated=True)
    _keys(value, {"schema_version", "kind", "status", "files"})
    expected = {"schema_version": 1, "kind": kind, "status": "complete",
                "files": _inventory({n: b for n, b in bodies.items() if n != "commit.json"})}
    _require(_canonical(value) == _canonical(expected), "HASH_MISMATCH")
    return value


def _validate_prepared(bodies):
    commit = _validate_commit(bodies, "financial-preparation-commit")
    inputs = {name: body for name, body in bodies.items() if name.startswith("inputs/")}
    _require(set(bodies) == set(inputs) | {"packet.json", "review.json", "review.txt", "commit.json"}, "OUTPUT_INCOMPLETE")
    packet = _json(bodies["packet.json"], 32 * MIB, generated=True)
    _keys(packet, {"schema_version", "kind", "packet_id", "created_at_utc", "supersedes_packet_sha256", "input_manifest", "pdf_manifest", "rows", "limits"})
    expected, registry, documents = _derive_packet(inputs, created_at_utc=packet["created_at_utc"], packet_id=packet["packet_id"], pdf_manifest=packet["pdf_manifest"])
    _require(_canonical(expected) == bodies["packet.json"], "HASH_MISMATCH")
    review = _json(bodies["review.json"], 32 * MIB, generated=True)
    _require(_canonical(_blank_review(packet)) == bodies["review.json"], "IMMUTABLE_FIELD_CHANGED")
    try:
        line = bodies["review.txt"].decode("utf-8").split("\n", 1)[0]
        _require(line.startswith("Local source directory: "), "HASH_MISMATCH")
        locator = _json(line[len("Local source directory: "):].encode(), 32768)
        _require(type(locator) is str and Path(locator).is_absolute(), "UNSAFE_PATH")
    except (UnicodeError, ValueError, TypeError):
        raise FinancialAdjudicationError("HASH_MISMATCH") from None
    _require(_review_text(packet, registry, locator) == bodies["review.txt"], "HASH_MISMATCH")
    return {"kind": "prepared", "packet": packet, "review": review, "commit": commit,
        "commit_sha256": _sha(bodies["commit.json"]), "financial_packet_commit_sha256": _sha(bodies["commit.json"])}, registry, documents


def _validate_bundle(bodies):
    if "packet.json" in bodies:
        return _validate_prepared(bodies)[0]
    _require(set(bodies) - {n for n in bodies if n.startswith("packet/")} == _IMPORT_ROOT - {"packet"}, "OUTPUT_INCOMPLETE")
    commit = _validate_commit(bodies, "financial-import-commit")
    prepared_bodies = {name[7:]: body for name, body in bodies.items() if name.startswith("packet/")}
    prepared, _, _ = _validate_prepared(prepared_bodies)
    ledger = _json(bodies["ledger.json"], 32 * MIB, generated=True)
    _keys(ledger, {"schema_version", "kind", "packet_sha256", "prepared_commit_sha256", "raw_review_sha256", "predecessor", "imported_at_utc", "rows", "summary", "limits"})
    expected = _ledger(prepared["packet"], prepared["commit_sha256"], bodies["supplied-review.json"], ledger["imported_at_utc"], ledger["predecessor"])
    _require(_canonical(expected) == bodies["ledger.json"], "HASH_MISMATCH")
    export_body, export_map = _export(prepared["packet"], ledger)
    _require(export_body == bodies["accepted-questions.jsonl"] and _canonical(export_map) == bodies["export-map.json"], "HASH_MISMATCH")
    return {"kind": "imported", "packet": prepared["packet"], "review": _json(bodies["supplied-review.json"], 32 * MIB),
        "ledger": ledger, "export_map": export_map, "commit": commit,
        "commit_sha256": _sha(bodies["commit.json"]), "financial_import_commit_sha256": _sha(bodies["commit.json"])}


def load_financial_bundle(directory: Path) -> dict:
    """Verify the fixed historical graph; never access external PDFs or history."""
    identities = {}
    bodies = _graph_read(directory, identity_snapshot=identities)
    result = _validate_bundle(bodies)
    _require(_graph_read(directory, identity_snapshot=identities) == bodies, "INPUT_CHANGED")
    return result


def _write_file(path, body):
    with path.open("xb") as handle:
        handle.write(body)
        handle.flush()
        os.fsync(handle.fileno())


def _write_bundle(output, bodies, kind, recheck):
    _require(len(bodies) + 1 <= MAX_GRAPH_FILES, "BUDGET_EXCEEDED")
    for name, body in bodies.items():
        _relative(name)
        cap = MIB if name.endswith("questions.jsonl") else 16 * MIB if "/rationales/" in name or name.endswith("native-index.json") else 32 * MIB
        _require(len(body) <= cap, "BUDGET_EXCEEDED")
    commit = _canonical({"schema_version": 1, "kind": kind, "status": "complete", "files": _inventory(bodies)})
    _require(sum(map(len, bodies.values())) + len(commit) <= MAX_GRAPH_BYTES, "BUDGET_EXCEEDED")
    parent_identity = _identity(output.parent)[:2]
    recheck()
    _path(output, missing=True)
    try:
        output.mkdir()
    except FileExistsError:
        raise FinancialAdjudicationError("OUTPUT_EXISTS") from None
    except OSError:
        raise FinancialAdjudicationError("OUTPUT_WRITE_FAILED") from None
    output_identity = _identity(output)[:2]
    try:
        directories = sorted({str(Path(name).parent) for name in bodies if Path(name).parent != Path(".")}, key=lambda n: (len(Path(n).parts), n))
        for directory in directories:
            (output / directory).mkdir(exist_ok=True)
        for name, body in sorted(bodies.items()):
            _write_file(output / name, body)
        _require(_graph_read(output) == bodies, "INPUT_CHANGED")
        recheck()
        _require(_identity(output.parent)[:2] == parent_identity and _identity(output)[:2] == output_identity, "INPUT_CHANGED")
        _write_file(output / "commit.json", commit)
        result = load_financial_bundle(output)
        _require(_graph_read(output) == {**bodies, "commit.json": commit}, "INPUT_CHANGED")
        return result
    except OSError:
        # Includes fsync/readback failure after valid commit bytes: leave the
        # actual graph untouched, acknowledge no success, never auto-retry.
        raise FinancialAdjudicationError("OUTPUT_WRITE_FAILED") from None


def prepare_financial_review(*, questions_path: Path, source_registry_path: Path,
        fiscal_declarations_path: Path, cell_index_path: Path, source_plan_path: Path,
        provenance_path: Path | None = None, rationale_dir: Path | None = None,
        source_dir: Path, output_dir: Path) -> dict:
    """Prepare a blank finite DEV packet using only explicit cell mappings."""
    source = _path(source_dir, directory=True)
    paths = {name: _path(value) for name, value in (
        ("inputs/questions.jsonl", questions_path), ("inputs/registry.json", source_registry_path),
        ("inputs/fiscal-declarations.json", fiscal_declarations_path), ("inputs/native-index.json", cell_index_path),
        ("inputs/source-plan.json", source_plan_path))}
    if provenance_path is not None:
        paths["inputs/provenance.json"] = _path(provenance_path)
    rationale_root = _path(rationale_dir, directory=True) if rationale_dir is not None else None
    output = _output(output_dir, [source, *paths.values(), *([rationale_root] if rationale_root else [])])
    initial_identities = _identities(paths.values())
    initial = _capture_inputs(paths)
    _same_identities(initial_identities)
    plan = _json(initial["inputs/source-plan.json"], MIB)
    # Descriptor filename preflight is intentionally finite; full closed-schema
    # and all typed rationale validation follow before any source-PDF read.
    _require(type(plan) is dict and type(plan.get("rationales")) is list)
    _list(plan["rationales"], 4096)
    for descriptor in plan["rationales"]:
        _keys(descriptor, _RATIONALE_FIELDS, "INVALID_RATIONALE")
        _basename(descriptor["artifact_filename"])
        _require(rationale_root is not None, "INVALID_RATIONALE")
        name = "inputs/rationales/" + descriptor["artifact_filename"]
        _require(name not in paths, "INVALID_RATIONALE")
        paths[name] = _path(rationale_root / descriptor["artifact_filename"])
    _require(len(paths) + 4 <= MAX_GRAPH_FILES, "BUDGET_EXCEEDED")
    input_identities = _identities(paths.values())
    bodies = _capture_inputs(paths)
    _same_identities(initial_identities)
    _same_identities(input_identities)
    _require(all(bodies[name] == body for name, body in initial.items()), "INPUT_CHANGED")
    created = _now()
    packet_id = "financial-" + _sha(_canonical(_inventory(bodies)))[:24]
    packet, registry, documents = _derive_packet(bodies, created_at_utc=created, packet_id=packet_id)
    pdf_identities = _identities(source / registry[doc]["filename"] for doc in documents)
    source_identity = _identity(source)[:2]
    manifest = _pdfs(source, registry, documents, paths.values())
    _same_identities(pdf_identities)
    packet["pdf_manifest"] = manifest
    generated = {**bodies, "packet.json": _canonical(packet), "review.json": _canonical(_blank_review(packet)),
        "review.txt": _review_text(packet, registry, source)}
    def recheck():
        _output(output, [source, *paths.values()]) if not output.exists() else None
        _same_identities(input_identities)
        _same_identities(pdf_identities)
        _require(_identity(source)[:2] == source_identity, "INPUT_CHANGED")
        _require(_capture_inputs(paths) == bodies, "INPUT_CHANGED")
        _require(_pdfs(source, registry, documents, paths.values()) == manifest, "INPUT_CHANGED")
        _same_identities(input_identities)
        _same_identities(pdf_identities)
    return _write_bundle(output, generated, "financial-preparation-commit", recheck)


def import_financial_review(*, packet_dir: Path, review_path: Path, source_dir: Path,
        output_dir: Path, predecessor_dir: Path | None = None) -> dict:
    """Retain every supplied decision and export only accepted representable rows."""
    packet_root = _path(packet_dir, directory=True)
    review_file = _path(review_path)
    source = _path(source_dir, directory=True)
    predecessor_root = _path(predecessor_dir, directory=True) if predecessor_dir is not None else None
    output = _output(output_dir, [packet_root, review_file, source, *([predecessor_root] if predecessor_root else [])])
    _require(not review_file.is_relative_to(packet_root), "UNSAFE_PATH")
    prepared_identities = {}
    prepared_bodies = _graph_read(packet_root, identity_snapshot=prepared_identities)
    prepared, registry, documents = _validate_prepared(prepared_bodies)
    # The entire copied graph plus import overhead must fit before copying or
    # streaming a PDF, even if every supplied decision will remain null.
    _require(len(prepared_bodies) + 5 <= MAX_GRAPH_FILES, "BUDGET_EXCEEDED")
    _require(sum(map(len, prepared_bodies.values())) <= MAX_GRAPH_BYTES, "BUDGET_EXCEEDED")
    review_identity = _identity(review_file)
    review_body = _read(review_file, 32 * MIB)
    _require(_identity(review_file) == review_identity, "INPUT_CHANGED")
    predecessor, predecessor_bodies = None, None
    predecessor_identities = {}
    if predecessor_root is not None:
        _require(predecessor_root != packet_root and not predecessor_root.is_relative_to(packet_root), "PREDECESSOR_MISMATCH")
        predecessor_bodies = _graph_read(predecessor_root, identity_snapshot=predecessor_identities)
        prior = _validate_bundle(predecessor_bodies)
        _require(prior["kind"] == "imported" and prior["ledger"]["packet_sha256"] == _sha(prepared_bodies["packet.json"]), "PREDECESSOR_MISMATCH")
        predecessor = {"commit_sha256": prior["commit_sha256"], "ledger_sha256": _sha(predecessor_bodies["ledger.json"])}
    ledger = _ledger(prepared["packet"], prepared["commit_sha256"], review_body, _now(), predecessor)
    export_body, export_map = _export(prepared["packet"], ledger)
    bodies = {"packet/" + name: body for name, body in prepared_bodies.items()}
    bodies.update({"supplied-review.json": review_body, "ledger.json": _canonical(ledger),
        "accepted-questions.jsonl": export_body, "export-map.json": _canonical(export_map)})
    _require(sum(map(len, bodies.values())) <= MAX_GRAPH_BYTES and len(bodies) + 1 <= MAX_GRAPH_FILES, "BUDGET_EXCEEDED")
    all_inputs = [packet_root / name for name in prepared_bodies] + [review_file]
    if predecessor_bodies is not None:
        all_inputs += [predecessor_root / name for name in predecessor_bodies]
    pdf_identities = _identities(source / registry[doc]["filename"] for doc in documents)
    source_identity = _identity(source)[:2]
    manifest = _pdfs(source, registry, documents, all_inputs)
    _same_identities(pdf_identities)
    _require(_canonical(manifest) == _canonical(prepared["packet"]["pdf_manifest"]), "INPUT_CHANGED")
    def recheck():
        _require(_graph_read(packet_root, identity_snapshot=prepared_identities) == prepared_bodies, "INPUT_CHANGED")
        _require(_identity(review_file) == review_identity, "INPUT_CHANGED")
        _require(_read(review_file, 32 * MIB) == review_body, "INPUT_CHANGED")
        if predecessor_root is not None:
            _require(_graph_read(predecessor_root, identity_snapshot=predecessor_identities) == predecessor_bodies, "INPUT_CHANGED")
        _same_identities(pdf_identities)
        _require(_identity(source)[:2] == source_identity, "INPUT_CHANGED")
        _require(_pdfs(source, registry, documents, all_inputs) == manifest, "INPUT_CHANGED")
        _require(_identity(review_file) == review_identity, "INPUT_CHANGED")
        _same_identities(pdf_identities)
    return _write_bundle(output, bodies, "financial-import-commit", recheck)
