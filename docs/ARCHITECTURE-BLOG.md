# NVIDIA Financial-Report RAG Architecture: Evidence-First Ingestion, Period Routing & Failure-Contract API

> Architectural breakdown of `1235357/nvidia-financial-rag` — an **AGPL-3.0-or-later** Python library and authenticated FastAPI boundary combining byte-verified corpus manifests, coordinate-sorted PDF/statement table indexing, deterministic `EvidenceService` gating, and explicit semantic refusal semantics (`can_answer=false` vs `503`/`504`).

![NVIDIA Financial-Report RAG API Architecture](figures/nvidia-rag-api-architecture.svg)

*Figure: Two-panel Kunling architecture diagram ([editable `.drawio` source](figures/nvidia-rag-api-architecture.drawio)). Left: external callers & corporate filing PDFs flowing through byte-verified manifest loaders, FastAPI route discrimination (`/v1/query` vs `/v1/statement-candidates`), deterministic `EvidenceService` + `ReportCatalog` routing, and guarded `GroundedRagService` generation. Right: zoom-in verification checks separating lexical/dense abstention, operational `503`/`504` envelopes, and table-cell source binding.*

---

## 1. Evidence-First Engineering Philosophy (`README.md`)

Unlike opaque RAG wrappers that blur retrieval confidence, generation errors, and ungrounded answers inside uniform HTTP `200` strings, `nvidia-financial-rag` treats every pipeline stage as an explicit, testable contract:

- **Financial Readiness Honesty**: Documented ten-report (`3,240` chunk BGE benchmark) and expanded (`35` query / `175` cosine trace) evaluations openly preserve negative cases where global semantic similarity admits wrong fiscal periods or misses same-cell statement targets (`human gold = 0`).
- **Source-Bound Identity (`load_api_provenance`, `serving.py`)**: Startup verification binds reviewed provenance to exact SHA-256 digests (`chunks_sha256`), rejects `pending.json` / `failure.json` artifacts and symlinks outside the artifact directory (`_CorpusClosure`), and blocks missing `display`/`index` permissions before traffic arrives.

---

## 2. Subsystem Functional Decomposition (Diagram Nodes 1–6)

| Component | Module (`src/nvidia_rag/`) | Contract / Parameter | Failure Mode Prevented |
| :---: | :--- | :--- | :--- |
| **1. Strict Bearer & Schema Gate** | `api.py` (`QueryRequest`) | Constant `Authorization: Bearer ...` env token; `extra="forbid"`, `1..500` non-blank question, `_SAFE_REQUEST_ID` -> `X-Request-ID` | Rejects unknown JSON fields (`422`), invalid bearer callers (`401`), and browser/redirect credential leaks |
| **2. Provenance Closure & Preflight** | `serving.py` (`_CorpusClosure`), `api.py` (`load_api_provenance`) | Verifies `manifest.json`, `chunks.jsonl`, `build-receipt.json` hashes before AND during startup; rejects symlinks & `pending.json` | Eliminates stale/tampered index serving or misattributed corpus licensing |
| **3. Statement-Cell Index (`Opt-In`)** | `period_routing.py` (`ReportCatalog`), `structured_income.py`, `statement_api.py`, `statement_fields_api.py` | Extracts immutable cell tuples (`204` quarterly + `327` annual cells across `ColumnPeriod` / `duration_months`) queried via `POST /v1/statement-candidates` | Prevents conflating annual 12-month vs quarterly durations; returns `503 STATEMENT_INDEX_NOT_CONFIGURED` when unconfigured |
| **4. Bounded `EvidenceService`** | `service.py`, `core.py` (`select_evidence`) | Calls injected `Retriever.retrieve(query, top_k=5)`, filters against calibrated threshold (`0.78`), builds `GroundedContext` | Forces deterministic `can_answer=false` refusal with `evidence_passed=false` when top evidence fails threshold |
| **5. `GroundedRagService` Generation** | `generation.py` | Wraps verified `GroundedContext` into OpenAI-compatible or local Transformers backends with prompt-budget & citation validation vetoes | Retains already-established gated evidence even when LLM generation fails or times out |
| **6. Distinct Operational HTTP Envelopes** | `api.py` (`run_api.py`) | Grounded answer / semantic refusal / validation veto -> `200` (`error_code: null`); missing upstream -> `503`; transport timeout -> `504` | Never disguises transport crashes as "no relevant evidence" and never leaks raw stack/upstream bodies |

---

## 3. Running Package Tests & Diagram Regeneration

Core Python package tests (PDF extraction, period routing, statement fields, lexical controls, index integrity, and evaluation budgets) run directly under `pytest`; optional FastAPI integration suites require installing `.[dev,api]`:

```bash
# Full dev + API suite (with fastapi + httpx installed)
python -m pytest -q

# Recompile architecture SVG with strict geometry checks
python scripts/render_drawio_svg.py --no-embed-font --check
```
