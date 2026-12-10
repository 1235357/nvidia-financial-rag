# NVIDIA Financial-Report RAG Architecture: Evidence-First Ingestion, Period Routing & Failure-Contract API

> Architectural breakdown of `1235357/nvidia-financial-rag` — an **AGPL-3.0-or-later** Python library and authenticated FastAPI boundary combining byte-verified corpus manifests, coordinate-sorted PDF/statement table indexing, deterministic `EvidenceService` gating, and explicit semantic refusal semantics (`can_answer=false` vs `503`/`504`).

![NVIDIA Financial-Report RAG API Architecture](figures/nvidia-rag-api-architecture.svg)

*Figure: Two-panel Clear-Paper v5 architecture diagram ([editable `.drawio` source](figures/nvidia-rag-api-architecture.drawio)). Left: external callers & corporate filing PDFs flowing through byte-verified manifest loaders, FastAPI route discrimination (`/v1/query` vs `/v1/statement-candidates`), deterministic `EvidenceService` + `ReportCatalog` routing, and guarded `GroundedRagService` generation. Right: zoom-in verification checks separating lexical/dense abstention, operational `503`/`504` envelopes, and table-cell source binding.*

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

## 3. End-to-End Pipeline, Threshold Gating & Structured Statement Selection

### 3.1 Two-Phase Ingestion & Shared Index Boundary

![End-to-End Anyscale RAG Architecture](figures/01-rag-anyscale-architecture.svg)

*Figure: Offline corpus ingestion and cryptographic closure feeding the shared immutable vector store, paired with bounded online cosine retrieval and guarded refusal ([editable .drawio](figures/01-rag-anyscale-architecture.drawio)).*

![Anyscale RAG Quickstart End-to-End Flow](figures/01c-anyscale-quickstart-e2e.svg)

*Figure: Compact two-stage quickstart topology showing document parsing, 5-card chunking, shared vector index lookup, and prompt-grounded response ([editable .drawio](figures/01c-anyscale-quickstart-e2e.drawio)).*

### 3.2 Cosine Ranking, Two-Stage Reranking & Period Verification (`0.78` Gate)

![Cosine Ranking vs. Threshold & Period Decoy Rejection](figures/03-ranking-vs-threshold.svg)

*Figure: High semantic similarity (`>= 0.78`) does not guarantee period or financial-cell validity — quarter/duration matching and unit checks isolate `FY25` decoys ([editable .drawio](figures/03-ranking-vs-threshold.drawio)).*

![Two-Stage Bi-Encoder Recall to Cross-Encoder Reranking](figures/03d-biencoder-to-crossencoder-rerank.svg)

*Figure: Separating fast offline bi-encoder vector recall (`Top-50`) from token-level cross-encoder scoring (`Top-5`) prevents precision dilution without indexing bottlenecks ([editable .drawio](figures/03d-biencoder-to-crossencoder-rerank.drawio)).*

### 3.3 Hybrid Routing Across Prose, Metadata Filters & Structured Tables

![Structured Data RAG — Metadata, Table & SQL Routing](figures/09-structured-data-rag.svg)

*Figure: Intent routing across narrative vector retrieval, fiscal period metadata filters, and `ReportCatalog` deterministic statement-cell selection before arithmetic verification ([editable .drawio](figures/09-structured-data-rag.drawio)).*

### 3.4 RAG Triad & Evaluation Metrics Calibration

![RAG Triad — Context Relevance, Groundedness and Answer Relevance](figures/06c-rag-triad-metrics.svg)

*Figure: Decoupled retrieval (`Recall@K`, `Precision@K`, `MRR`) paired with Context Relevance, Groundedness/Faithfulness, and Answer Relevance triad checks ([editable .drawio](figures/06c-rag-triad-metrics.drawio)).*

---

## 4. Offline Batch Evaluation & Production Scaling Blueprints

While the released `nvidia-financial-rag` package runs cleanly on a single-host CPU/GPU (`nvidia-rag-evaluate` and `nvidia-rag-serve-corpus`), scaling corpus indexing and model-graded evaluation across multi-document enterprise workloads follows Anyscale's heterogeneous Ray Data & KV-prefix architecture:

### 4.1 Batch Ray Data CPU Metrics vs. Ray Data LLM Judge Pools

![Online Request Serving vs. Offline Batch Ray Data Evaluation](figures/06b-eval-online-vs-batch-ray.svg)

*Figure: Blueprint separating latency-bounded online serving from offline batch CPU metric scoring (`Recall@K`, `MRR`, schema checks) and asynchronous GPU judge pools ([editable .drawio](figures/06b-eval-online-vs-batch-ray.drawio)).*

### 4.2 Heterogeneous CPU Parsing + Stateful GPU Embedding Actors

![Heterogeneous Distributed Ingestion with Ray Data](figures/10a-heterogeneous-ingestion-ray.svg)

*Figure: Scaling PDF parsing and UTF-16 chunking horizontally on stateless CPU actors while streaming Arrow batches to pinned GPU embedding actors ([editable .drawio](figures/10a-heterogeneous-ingestion-ray.drawio)).*

### 4.3 Prefix-Cache Affinity Routing & Multi-Level Cache Tiers

![Prefix-Affinity Routing & Multi-Level Cache](figures/10b-serving-prefix-multilevel-cache.svg)

*Figure: Affinity routing by shared system-prompt and document prefix keys alongside multi-level L1/L2/L3 caches and version-driven invalidation ([editable .drawio](figures/10b-serving-prefix-multilevel-cache.drawio)).*

---

## 5. Running Package Tests & Diagram Regeneration

Core Python package tests (PDF extraction, period routing, statement fields, lexical controls, index integrity, and evaluation budgets) run directly under `pytest`; optional FastAPI integration suites require installing `.[dev,api]`:

```bash
# Full dev + API suite (with fastapi + httpx installed)
python -m pytest -o addopts= -q tests

# Recompile all architecture SVGs with strict geometry checks
python scripts/render_drawio_svg.py --all --no-embed-font --check
```
