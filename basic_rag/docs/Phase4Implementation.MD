# Phase 4 Implementation (`basic_rag`: Hybrid Search with Weighted RRF)

## Goal Description

Combine **Dense semantic search** (OpenAI `text-embedding-3-small`) and **Sparse BM25 keyword search** (`Modifier.IDF`) over the `people_hybrid` Qdrant collection using **Weighted Reciprocal Rank Fusion (RRF)**, then pass the fused top-k chunks to `gpt-4o-mini` for grounded answer generation.

### Weighted RRF Formula

$$\text{RRF}_{\text{weighted}}(d) = w_{\text{dense}} \cdot \frac{1}{c + \text{rank}_{\text{dense}}(d)} + w_{\text{sparse}} \cdot \frac{1}{c + \text{rank}_{\text{sparse}}(d)}$$

- Smoothing constant: $c = 60$
- Weights: $w_{\text{dense}} = 0.60$ (**60% dense**), $w_{\text{sparse}} = 0.40$ (**40% sparse**)
- Ranks are **1-indexed** (`1, 2, 3, ...`) within each retriever's candidate list; if a chunk appears in only one list, the missing retriever contributes `0.0`.

```mermaid
flowchart LR
    Q["User Query"] --> D["Dense Search\n(using='dense', limit=10, threshold=None)"]
    Q --> S["Sparse BM25 Search\n(using='sparse', limit=10)"]
    D -->|"weight = 0.60"| RRF["Weighted RRF Fusion\n0.60/(60+rank_d) + 0.40/(60+rank_s)"]
    S -->|"weight = 0.40"| RRF
    RRF -->|"Top-K Fused Chunks"| LLM["llm.py (gpt-4o-mini)\nGrounded Answer + Citations"]
```

---

## Implemented Changes

### 1. Weighted RRF & Hybrid Retrieval

#### [MODIFY] [retriever.py](../retriever.py)
- Added RRF configuration constants:
  - `RRF_K = 60`
  - `DEFAULT_DENSE_WEIGHT = 0.60`
  - `DEFAULT_SPARSE_WEIGHT = 0.40`
  - `DEFAULT_PREFETCH_K = 10`
- Extended `RetrievedChunk` with optional `dense_rank: int | None = None` and `sparse_rank: int | None = None`.
- Added `_hits_to_chunks()` helper and `reciprocal_rank_fusion(dense_chunks, sparse_chunks, top_k=5, c=60, dense_weight=0.60, sparse_weight=0.40)` to deduplicate by `(source_file, chunk_index)`, compute weighted RRF scores, and return the top-k chunks.
- Added `mode == "hybrid"` in `retrieve_relevant_chunks(...)`:
  - Fetches `max(top_k, 10)` candidates from `"dense"` (`score_threshold=None`) and `max(top_k, 10)` candidates from `"sparse"` in `people_hybrid`.
  - Fuses both lists via `reciprocal_rank_fusion(...)`.

---

### 2. CLI & LLM Integration

#### [MODIFY] [querying_pipeline.py](../querying_pipeline.py) & [llm.py](../llm.py)
- Updated `--mode` to `choices=["hybrid", "dense", "sparse"]` with `default="hybrid"`.
- Added `--dense-weight` (default `0.60`) and `--sparse-weight` (default `0.40`) CLI arguments.
- Added `SHOW_CHUNKS_WITH_ANSWER = False` toggle and `--show-chunks` (alias `--show-sources`) / `--llm-only` CLI flags (paired with `include_sources` in `generate_answer()`):
  - `--llm-only` (default): prints only the grounded LLM answer.
  - `--show-chunks`: prints the full retrieved chunks with RRF scores, `dense_rank`, and `sparse_rank`, followed by the LLM answer and `Sources:` footer.

---

## Verification

1. **Syntax & Weighted RRF Unit Math**:
   - Verified `0.60 / (60 + 1) + 0.40 / (60 + 2)` and deduplication/ranking across mock dense and sparse lists.
2. **Live Hybrid Queries**:
   ```powershell
   python basic_rag/querying_pipeline.py --mode hybrid --show-chunks "when was sam altman born"
   python basic_rag/querying_pipeline.py --mode hybrid --llm-only "What is Dario Amodei's stance on AI safety?"
   ```
   - Confirmed `--show-chunks` displays full chunks + RRF scores with `dense_rank` / `sparse_rank` + cited answer, and `--llm-only` prints only the grounded LLM answer.
