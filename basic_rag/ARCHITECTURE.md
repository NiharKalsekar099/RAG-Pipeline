# Retrieval Architecture (`basic_rag`)

This document illustrates how **Dense** and **Sparse (BM25)** retrieval work over the shared Qdrant knowledge base in `basic_rag/`.

```mermaid
flowchart TB
    subgraph Shared["1. Shared Chunking (Indexing)"]
        D["basic_rag/data/*.txt"] --> L["loader.py + cleaning.py\n(clean_text & chunk_document)"]
        L --> CH["131 Natural-Language Chunks\n(stored once in payload['text'])"]
    end

    CH --> DE["embeddings.py\nOpenAI text-embedding-3-small\n(1536-dim vector)"]
    CH --> SC["clean_for_bm25()\nlowercase, strip punct/spaces,\nremove stopwords"]
    SC --> SE["sparse_embeddings.py\nBM25 TF (k1=1.5) + doc length (b=0.75)\ncrc32 token indices"]

    DE --> QD[("Qdrant Point\n'dense' (HNSW Cosine)\n'sparse' (Inverted Index + IDF)\npayload['text']")]
    SE --> QD

    subgraph DensePath["2A. Dense Retrieval (--mode dense)"]
        Q1["User Query"] --> QE1["create_embeddings()\n1536-dim query vector"]
        QE1 --> QS1["Qdrant Cosine Search\n(score_threshold=0.35, top_k=5)"]
        QS1 --> R1["Top-K Semantic Chunks"]
        R1 --> LLM["llm.py (gpt-4o-mini)\nGrounded Answer + Citations"]
    end

    subgraph SparsePath["2B. Sparse BM25 Retrieval (--mode sparse)"]
        Q2["User Query"] --> QC2["clean_for_bm25() +\ncreate_sparse_query_vector()"]
        QC2 --> QS2["Qdrant Inverted Index\nusing='sparse' + Modifier.IDF"]
        QS2 --> R2["Top-K Exact Keyword Chunks\n(BM25 Score, printed directly)"]
    end

    QD --> QS1
    QD --> QS2
```

## Dense vs. Sparse Comparison

| Aspect | Dense (`--mode dense`) | Sparse BM25 (`--mode sparse`) |
| --- | --- | --- |
| **Matches on** | Semantic meaning & synonyms | Exact keywords & rare terms |
| **Text preprocessing** | `clean_text()` only (keeps stopwords & grammar) | `clean_for_bm25()` (lowercased, no punct/stopwords) |
| **Vector representation** | 1536-dim dense floats (`text-embedding-3-small`) | `(indices, values)` sparse pairs (`k1=1.5, b=0.75`) |
| **Qdrant index** | HNSW graph (`Cosine` similarity, `0`–`1`) | Inverted index (`Modifier.IDF`, unbounded BM25 score) |
| **Output** | Passes chunks to `gpt-4o-mini` for a cited answer | Prints retrieved chunks + BM25 scores directly |
