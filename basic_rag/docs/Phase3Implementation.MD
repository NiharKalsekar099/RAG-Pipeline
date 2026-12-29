# Phase 3 Implementation (`basic_rag`: BM25 Sparse Retrieval)

## Goal Description

Extend `basic_rag/`—which previously supported only dense semantic search (`text-embedding-3-small` in Qdrant)—with **BM25 sparse keyword retrieval** stored in a hybrid-ready Qdrant Cloud collection (`people_hybrid`).

Each chunk is stored **once** in `people_hybrid` with its original natural-language `payload["text"]` and **two named vectors**:
- **`"dense"`**: 1536-dimensional OpenAI embedding (`Cosine` distance, HNSW index)
- **`"sparse"`**: BM25 term-frequency vector (`Modifier.IDF`, inverted index)

```mermaid
flowchart LR
    subgraph Indexing ["Indexing (indexing_pipeline.py)"]
        A["loader.py + cleaning.py\n(clean_text + chunk_document)"] --> B["embeddings.py\n(1536-dim Dense)"]
        A --> C["clean_for_bm25()\n(spaces, punct, stopwords, tokens)"]
        C --> D["sparse_embeddings.py\n(BM25 TF k1=1.5 + doc length b=0.75)"]
        B --> E["vector_store.py\nQdrant 'people_hybrid' (dense + sparse w/ IDF)"]
        D --> E
    end

    subgraph Querying ["Sparse Querying (querying_pipeline.py --mode sparse)"]
        F["User Query"] --> G["clean_for_bm25() + create_sparse_query_vector()"]
        G --> H["retriever.py\nquery_points(using='sparse')"]
        H --> I["Top-K Chunks (BM25 Score + Metadata)"]
    end

    E --> H
```

---

## Implemented Changes

### 1. BM25 Text Preprocessing

#### [MODIFY] [cleaning.py](../cleaning.py)
Kept `clean_text()` and `chunk_document()` unchanged so dense embeddings and `payload["text"]` retain full natural-language quality. Added:
- `DEFAULT_STOPWORDS`: Compact English stopword set (`frozenset[str]`).
- `clean_for_bm25(text, stopwords=DEFAULT_STOPWORDS) -> list[str]`:
  1. Applies Unicode `NFKC` normalization and lowercasing.
  2. Strips punctuation and special characters (`re.sub(r"[^a-z0-9\s]", " ", normalized)`).
  3. Collapses extra whitespace (`re.sub(r"\s+", " ", alnum_only).strip()`).
  4. Filters out 1-character noise tokens and stopwords.

---

### 2. BM25 Sparse Vector Generation

#### [NEW] [sparse_embeddings.py](../sparse_embeddings.py)
- **Constants**: `DENSE_VECTOR_NAME = "dense"`, `SPARSE_VECTOR_NAME = "sparse"`, `BM25_K1 = 1.5`, `BM25_B = 0.75`.
- **`token_to_index(token: str) -> int`**: Deterministically maps each token to a non-negative 31-bit integer index using `zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF`.
- **`create_sparse_embeddings(texts: list[str], k1=1.5, b=0.75) -> list[SparseVector]`**:
  - Tokenizes all chunks via `clean_for_bm25()` and computes average document length (`avgdl`).
  - Applies BM25 term-frequency saturation and document-length normalization for each unique token:
    $$\text{tf\_norm}(t, d) = \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$
  - Qdrant multiplies these weights by $\text{IDF}(t)$ at query time via `Modifier.IDF`.
- **`create_sparse_query_vector(query_text: str) -> SparseVector`**: Tokenizes the query with `clean_for_bm25()` and builds a term-frequency `SparseVector`.

---

### 3. Hybrid-Ready Qdrant Vector Store

#### [MODIFY] [vector_store.py](../vector_store.py)
- Added `DEFAULT_HYBRID_COLLECTION_NAME = "people_hybrid"`.
- Extended `ensure_collection(..., enable_sparse=False)` so when `enable_sparse=True`, it configures:
  - `vectors_config={"dense": VectorParams(size=1536, distance=Distance.COSINE)}`
  - `sparse_vectors_config={"sparse": SparseVectorParams(modifier=Modifier.IDF)}`
- Extended `upsert_chunks(..., sparse_vectors=None)` to store `vector={"dense": dense_vec, "sparse": sparse_vec}` on each `PointStruct` when sparse vectors are provided.

---

### 4. Indexing & Sparse Querying Pipelines

#### [MODIFY] [indexing_pipeline.py](../indexing_pipeline.py)
- Reuses `prepare_chunks()` (`load_documents` + `clean_text` + `chunk_document`).
- Generates both dense embeddings (`create_embeddings`) and BM25 sparse vectors (`create_sparse_embeddings`), then upserts both into `people_hybrid` (configured via `QDRANT_HYBRID_COLLECTION_NAME`).
- Updated `--dry-run` to also preview sample `clean_for_bm25()` tokens.

#### [MODIFY] [retriever.py](../retriever.py)
- Added `mode: str = "dense"` to `retrieve_relevant_chunks(...)` supporting `"dense"` and `"sparse"`.
- In `"sparse"` mode, builds `create_sparse_query_vector(query_text)` and queries Qdrant with `using="sparse"` (without the `[0, 1]` cosine `score_threshold`, since BM25 scores are unbounded positive floats).

#### [MODIFY] [querying_pipeline.py](../querying_pipeline.py)
- Added `--mode` (`choices=["hybrid", "dense", "sparse"]`, defaulting to `"hybrid"` as of Phase 4).
- In `sparse` mode, prints the retrieved chunks with person, section, source file, chunk index, BM25 score, and full chunk text directly without calling the OpenAI LLM.

---

## Verification

1. **Syntax & Dry-Run**:
   ```powershell
   python -m py_compile basic_rag/cleaning.py basic_rag/sparse_embeddings.py basic_rag/vector_store.py basic_rag/retriever.py basic_rag/indexing_pipeline.py basic_rag/querying_pipeline.py
   python basic_rag/indexing_pipeline.py --dry-run
   ```
   - Confirmed `131` chunks across `altman.txt` (38), `dario.txt` (14), and `musk.txt` (79), plus BM25 token extraction.
2. **Live Indexing (`people_hybrid`)**:
   ```powershell
   python basic_rag/indexing_pipeline.py
   ```
   - Created `people_hybrid` (`dense=1536 Cosine, sparse=BM25/IDF`) and upserted `131` points.
3. **Live Sparse Retrieval**:
   ```powershell
   python basic_rag/querying_pipeline.py --mode sparse --top-k 3 "when was sam altman born"
   ```
   - Top result: `Sam Altman — Introduction (altman.txt, chunk 2, BM25 score: 7.4122)` containing `"Altman was born in Chicago on April 22, 1985..."`.
