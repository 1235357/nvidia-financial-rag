# NVIDIA Financial-Report RAG Architecture: From Raw PDFs to Auditable Evidence & Scalable Serving

> A beginner-to-production engineering walkthrough of `1235357/nvidia-financial-rag` (**AGPL-3.0-or-later**) — showing how an authenticated Python & FastAPI RAG boundary separates offline document preparation from online query serving, guards against wrong-year financial table decoys, distinguishes semantic abstentions (`HTTP 200`, `can_answer=false`) from transport outages (`503` / `504`), and maps cleanly onto Anyscale's distributed Ray Data and Ray Serve LLM scaling patterns.

![NVIDIA Financial-Report RAG API Architecture](figures/nvidia-rag-api-architecture.svg)

*Figure 1: Clear-Paper v6 system boundary ([editable `.drawio` source](figures/nvidia-rag-api-architecture.drawio)). Left: filing PDFs pass through SHA-256 manifest verification (`_CorpusClosure`), FastAPI route selection (`/v1/query` vs `/v1/statement-candidates`), `EvidenceService` threshold gating (`0.78`), and optional `GroundedRagService` synthesis. Right: zoom-in verification checks separating semantic abstention, operational `503`/`504` envelopes, and structured cell binding.*

---

## 1. Why Financial RAG Needs Explicit Contracts (The Beginner Mental Model)

Imagine asking a general-purpose LLM: *"What was NVIDIA's Data Center revenue in Q2 FY2025, and how did it change year over year?"*

Without Retrieval-Augmented Generation (RAG), the model guesses from stale training weights. Even *with* a naive RAG prototype (splitting PDFs every 500 tokens and grabbing the top-3 cosine matches), three predictable failures occur on corporate filings:

1. **Broken Table Headers & Units**: A fixed-token splitter cuts a consolidated income statement mid-table. Row 14 (`"16,599 | 10,323"`) lands in a chunk without the column header (`"Three Months Ended July 28, 2024 vs. July 30, 2023"`) or unit banner (`"In millions"`).
2. **High-Cosine Wrong-Period Decoys**: Passages from FY2024 and FY2025 share nearly identical financial vocabulary (`"Data Center revenue increased due to Hopper GPU demand..."`), frequently scoring above `0.80` cosine similarity even when the fiscal period does not match the user's question.
3. **Silent Failure Collapse**: Prototype wrappers often return a plain HTTP `200` string whether the answer is grounded, ungrounded, timed out, or missing its vector index — leaving downstream callers unable to tell *"the filing does not state this"* apart from *"the model server crashed."*

`nvidia-financial-rag` addresses these three failure modes by enforcing **two decoupled lifecycles** and **typed HTTP / Python contracts** at every boundary.

---

## 2. Two Lifecycles: Offline Preparation vs. Online Query Execution

![End-to-End Anyscale RAG Architecture](figures/01-rag-anyscale-architecture.svg)

*Figure 2: Offline ingestion lifecycle (`Filings -> Pages -> Span Chunks -> SHA-256 Pinned Embedder -> Shared Vector Store`) decoupled from the bounded online query path ([editable `.drawio`](figures/01-rag-anyscale-architecture.drawio)).*

![Anyscale RAG Quickstart End-to-End Flow](figures/01c-anyscale-quickstart-e2e.svg)

*Figure 3: Five-step query pipeline (`① Query -> ② Query Embed -> ③ Vector DB Top-K -> ④ Prompt Render -> ⑤ Cited Response`) over an already-indexed corpus ([editable `.drawio`](figures/01c-anyscale-quickstart-e2e.drawio)).*

### Worked End-to-End Minimal Python Walkthrough

You can run the complete authenticated FastAPI boundary locally on any CPU without downloading external weights or private filings:

```python
import os
from fastapi.testclient import TestClient
from nvidia_rag.api import create_app
from nvidia_rag.core import ScoredChunk, TextChunk
from nvidia_rag.service import EvidenceService


class ToyFinancialRetriever:
    """Minimal consumer-injected retriever returning source-linked chunks."""

    def retrieve(self, question: str, *, top_k: int = 5) -> list[ScoredChunk]:
        chunk = TextChunk(
            chunk_id="synthetic-fy25-q2:p4:c0",
            doc_id="synthetic-fy25-q2",
            page_number=4,
            text="Three Months Ended Jul 28, 2024 (in $ millions) | Data Center revenue: 26,272",
        )
        score = 0.86 if "data center" in question.lower() else 0.42
        return [ScoredChunk(chunk=chunk, score=score)][:top_k]


service = EvidenceService(retriever=ToyFinancialRetriever(), threshold=0.78, top_k=5)
app = create_app(service=service, api_token="ephemeral-local-dev-token-32chars")
client = TestClient(app)

# 1. Passing evidence query -> HTTP 200, evidence_passed=True, retained citation
ok = client.post(
    "/v1/query",
    headers={"Authorization": "Bearer ephemeral-local-dev-token-32chars"},
    json={"question": "What was Data Center revenue?"},
).json()
assert ok["evidence_passed"] is True
assert ok["citations"][0]["page_number"] == 4

# 2. Out-of-scope query -> HTTP 200 semantic abstention (NOT a 500 crash!)
abstain = client.post(
    "/v1/query",
    headers={"Authorization": "Bearer ephemeral-local-dev-token-32chars"},
    json={"question": "What is autonomous vehicle unit volume in FY2029?"},
).json()
assert abstain["can_answer"] is False and abstain["error_code"] is None
```

---

## 3. Subsystem Functional Decomposition (Diagram Nodes 1–6)

| Component | Module (`src/nvidia_rag/`) | Contract / Parameter | Failure Mode Prevented |
| :---: | :--- | :--- | :--- |
| **1. Bearer & Schema Gate** | `api.py` (`QueryRequest`) | Constant-time `Authorization: Bearer ...` check; `extra="forbid"`, `1..500` non-blank question, `X-Request-ID` header | Rejects unknown JSON keys (`422`), unauthenticated callers (`401`), and redirect token leaks |
| **2. Provenance Closure** | `serving.py` (`_CorpusClosure`), `api.py` | Verifies `manifest.json`, `chunks.jsonl`, and `build-receipt.json` SHA-256 hashes at startup; rejects symlinks & `pending.json` | Eliminates serving half-built, tampered, or mismatched embedding snapshots |
| **3. Layout & Table Preservation** | `structured_income.py`, `period_routing.py` (`ReportCatalog`) | Extracts coordinate-bound cell tuples (`204` quarterly + `327` annual cells across `ColumnPeriod` and `duration_months`) | Stops conflating three-month, six-month, and twelve-month statement columns |
| **4. Bounded `EvidenceService`** | `service.py`, `core.py` (`select_evidence`) | Calls `Retriever.retrieve(query, top_k=5)` and enforces calibrated similarity gate (`0.78`) prior to prompt assembly | Forces deterministic `can_answer=false` abstention when top evidence falls below threshold |
| **5. `GroundedRagService`** | `generation.py` | Wraps gated `GroundedContext` into local or OpenAI-compatible generators with token-budget and citation validators | Preserves retrieved evidence in the HTTP response even if downstream generation times out |
| **6. Distinct HTTP Envelopes** | `api.py`, `run_api.py` | Grounded reply / semantic refusal -> `200` (`error_code: null`); missing upstream -> `503`; generation timeout -> `504` | Separates normal domain abstentions from infrastructure alerts in production monitoring |

---

## 4. Ingestion, Hybrid Retrieval, Reranking & Structured Statement Routing

### 4.1 Layout-Aware Extraction & Header-Prepended Table Serialization

When ingesting complex filings or scanned disclosures, raw text streams lose column alignment. Following Anyscale's data-ingestion blueprint, semi-structured tables should preserve **both** a header-prepended text representation (`Metric: Revenue | Period: Q2 FY25 | Unit: $M | Value: 30,040`) for retrieval and typed cell metadata (`doc_id`, `page`, `duration_months`, `unit`) for exact filtering:

![Poor OCR Mitigation & Dual-Index Table Persistence](figures/04d-ocr-table-dual-index.svg)

*Figure 4: Native PDF text / layout-aware OCR pipeline validating table schemas and persisting both flattened narrative vectors and header-locked structured records ([editable `.drawio`](figures/04d-ocr-table-dual-index.drawio)).*

### 4.2 Why Cosine Similarity Alone Is Not Period Confidence

In our recorded ten-report BGE benchmark (`3,240` chunks) and 35-query comparator (`175` verified dot products), unscoped cosine similarity admitted **5/6 global negative/wrong-period decoys** at a `0.78` threshold because dense encoders compress adjacent fiscal years into overlapping neighborhoods:

![Cosine Ranking vs. Threshold & Period Decoy Rejection](figures/03-ranking-vs-threshold.svg)

*Figure 5: Separating similarity ranking from threshold gating (`>= 0.78`) and explicit fiscal-period matching so high-scoring wrong-year decoys are held back ([editable `.drawio`](figures/03-ranking-vs-threshold.drawio)).*

### 4.3 Two-Stage Reranking: Bi-Encoder Recall vs. Cross-Encoder, ColBERT & Listwise Rerankers

To sharpen top-K precision without giving up millisecond first-pass recall, production pipelines retrieve `Top-50` candidates via hybrid search (Dense + lexical BM25 merged with Reciprocal Rank Fusion `1/(k + rank)`) and re-score them with token-level interaction:

![Two-Stage Bi-Encoder Recall to Cross-Encoder Reranking](figures/03d-biencoder-to-crossencoder-rerank.svg)

*Figure 6: Fast bi-encoder candidate generation (`Top-50`) feeding a supervised reranker (`Top-5`) before prompt assembly ([editable `.drawio`](figures/03d-biencoder-to-crossencoder-rerank.drawio)).*

![Three Reranking Paradigms — Listwise LLM vs. Cross-Encoder vs. ColBERT](figures/03f-reranking-paradigms-colbert.svg)

*Figure 7: Trade-offs across zero-shot Listwise LLM JSON reranking, full-attention Cross-Encoders (`BGE-reranker`), and pre-computed ColBERT `MaxSim` late interaction ([editable `.drawio`](figures/03f-reranking-paradigms-colbert.drawio)).*

### 4.4 Deterministic Statement-Cell Routing (`POST /v1/statement-candidates`)

LLMs are unreliable calculators. Whenever a question asks for exact statement cells, period comparisons, or multi-row sums, `nvidia-financial-rag` exposes an explicit statement-index route (`POST /v1/statement-candidates`) alongside narrative search — matching Anyscale's structured-data routing pattern:

![Structured Data RAG — Metadata, Table & SQL Routing](figures/09-structured-data-rag.svg)

*Figure 8: Routing prose lookups to vector search, exact attributes to metadata predicates, and numeric cell lookups to typed table/SQL selectors with unit verification ([editable `.drawio`](figures/09-structured-data-rag.drawio)).*

---

## 5. Evaluation (The RAG Triad) & Anyscale Ray Production Scaling Blueprints

### 5.1 Decoupling Retrieval Recall from Generator Faithfulness

Evaluating end-to-end string overlap (BLEU/ROUGE) hides which subsystem broke. Using the **RAG Triad**, engineers isolate failures immediately:
- **Low Context Relevance** (`Recall@K`, `NDCG@K`, `MRR` drop) → Fix PDF/table parsing, chunk boundaries, metadata filters, or hybrid RRF weights.
- **High Context Relevance + Low Groundedness/Faithfulness** → Fix grounding prompts, `temperature=0` constraints, citation validators, or delegate math to Python/SQL tools.
- **High Faithfulness + Low Answer Relevance** → Fix query rewriting or intent routing.

![RAG Triad — Context Relevance, Groundedness and Answer Relevance](figures/06c-rag-triad-metrics.svg)

*Figure 9: The RAG Triad connecting User Query, Retrieved Context, and Generated Answer alongside human-calibrated judge checks ([editable `.drawio`](figures/06c-rag-triad-metrics.drawio)).*

![Online Request Serving vs. Offline Batch Ray Data Evaluation](figures/06b-eval-online-vs-batch-ray.svg)

*Figure 10: Running large evaluation suites asynchronously with Ray Data CPU workers + Ray Data LLM batch judges so bursty eval runs never starve live user traffic ([editable `.drawio`](figures/06b-eval-online-vs-batch-ray.drawio)).*

### 5.2 Distributed Ingestion, Prefix-Cache Affinity & Speculative Decoding

When scaling from tens of SEC filings to millions of enterprise documents:
1. **Heterogeneous Ray Data Ingestion**: Run CPU-heavy PDF extraction and structural chunking on stateless CPU worker pools while streaming batches into stateful GPU embedding actors (loading model weights once per GPU replica) and writing immutable Parquet checkpoints before bulk Vector DB upserts.
2. **Prefix-Cache Affinity & Qualifier-Safe Caches**: Place static instructions and shared document context at the start of the prompt so `PrefixCacheAffinityRouter` routes related turns to vLLM replicas holding warm KV-cache blocks — while keying semantic caches on explicit temporal/entity qualifiers (`FY2024` vs `FY2025`).
3. **N-Gram Speculative Decoding & Vector Store Selection**: Because RAG replies copy phrases, entities, and citations from retrieved chunks, `2–4` token n-gram look-ahead drafting yields substantial decode speedups under near-greedy (`temperature=0`) settings.

![Heterogeneous Distributed Ingestion with Ray Data](figures/10a-heterogeneous-ingestion-ray.svg)

*Figure 11: Streaming heterogeneous Ray Data ingestion separating stateless CPU parsers from pinned GPU embedding actors ([editable `.drawio`](figures/10a-heterogeneous-ingestion-ray.drawio)).*

![Prefix-Affinity Routing & Multi-Level Cache](figures/10b-serving-prefix-multilevel-cache.svg)

*Figure 12: `PrefixCacheAffinityRouter` vLLM replica routing paired with L1 embedding, L2 qualifier-scoped semantic, and L3 KV prefix caches ([editable `.drawio`](figures/10b-serving-prefix-multilevel-cache.drawio)).*

![N-Gram Speculative Decoding & Production Vector DB Matrix](figures/10c-ngram-speculative-and-vectordb-matrix.svg)

*Figure 13: Top: n-gram draft-and-verify loop over templated RAG context. Bottom: Anyscale's 6-engine Vector DB selection matrix across Pinecone, Weaviate, Milvus, Qdrant, Chroma, and pgvector ([editable `.drawio`](figures/10c-ngram-speculative-and-vectordb-matrix.drawio)).*

---

## 6. Verification & Diagram Compilation Commands

```bash
# Run the full Python package & FastAPI contract test suite
python -m pytest -o addopts= -q tests

# Recompile and geometry-audit all 13 Clear-Paper v6 architecture SVGs
python scripts/render_drawio_svg.py --all --no-embed-font --check
```
