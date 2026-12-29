# RAG Pipeline

A modular Retrieval-Augmented Generation (RAG) pipeline built with Python, **Qdrant Cloud**, and **OpenAI** (`text-embedding-3-small` & `gpt-4o-mini`), supporting **dense semantic search**, **sparse BM25 keyword retrieval**, and **hybrid search with Weighted Reciprocal Rank Fusion (RRF)**.

---

## What Has Been Built

A multi-phase RAG system over biographical Wikipedia text files (`altman.txt`, `musk.txt`, `dario.txt` in `basic_rag/data/`):

- **Phase 1 — Indexing Pipeline (`basic_rag/indexing_pipeline.py`)**:
  - **Document Loading (`basic_rag/loader.py`)**: Loads raw `.txt` files and maps them to canonical person names (`Sam Altman`, `Elon Musk`, `Dario Amodei`).
  - **Cleaning & Chunking (`basic_rag/cleaning.py`)**: Strips Wikipedia formatting artifacts (citations, media/UI markers) and splits text into section-aware chunks with configurable size and overlap.
  - **Dense Embeddings (`basic_rag/embeddings.py`)**: Generates 1536-dimensional embeddings using OpenAI `text-embedding-3-small` with contextualized person/section prefixes.
  - **Sparse BM25 Vectors (`basic_rag/sparse_embeddings.py`)**: Cleans text for keyword matching (`clean_for_bm25()` — lowercasing, punctuation/extra-space removal, stopword filtering) and computes BM25 TF saturation (`k1=1.5`) + document-length normalization (`b=0.75`).
  - **Vector Storage (`basic_rag/vector_store.py`)**: Initializes the hybrid-ready Qdrant Cloud collection (`people_hybrid`) with named `"dense"` (`Cosine`) and `"sparse"` (`Modifier.IDF` inverted index) vectors on each chunk (supports `--dry-run`).

- **Phase 2 — Dense Querying & Generation Pipeline (`basic_rag/querying_pipeline.py --mode dense`)**:
  - **Retrieval (`basic_rag/retriever.py`)**: Embeds user queries and retrieves top-k relevant chunks from Qdrant Cloud using a cosine similarity score threshold.
  - **Grounded Generation (`basic_rag/llm.py`)**: Formats retrieved chunks into a grounded prompt and generates answers with OpenAI `gpt-4o-mini`, including inline source citations (`[Person — Section, chunk N]`) and fallback handling when context is insufficient.
  - **CLI Interface (`basic_rag/querying_pipeline.py`)**: Supports both interactive Q&A loops and single-shot CLI queries with `--top-k`, `--threshold`, and `--show-sources` options.

- **Phase 3 — BM25 Sparse Retrieval (`basic_rag/querying_pipeline.py --mode sparse`)**:
  - **Sparse Search (`basic_rag/retriever.py`)**: Tokenizes the query with `clean_for_bm25()`, builds a sparse query vector, and queries Qdrant's `"sparse"` inverted index (`Modifier.IDF`).
  - **Chunk Inspection**: Prints the top-k matching chunks and BM25 scores directly without calling the LLM.

- **Phase 4 — Hybrid Search with Weighted RRF (`basic_rag/querying_pipeline.py --mode hybrid`, default)**:
  - **Prefetch**: Fetches top-10 candidates from `"dense"` (`score_threshold=None`) and top-10 from `"sparse"` in `people_hybrid`.
  - **Weighted RRF Fusion (`basic_rag/retriever.py`)**: Combines rankings using $0.60 \cdot \frac{1}{60 + \text{rank}_{\text{dense}}} + 0.40 \cdot \frac{1}{60 + \text{rank}_{\text{sparse}}}$ (`c=60`, 60% dense / 40% sparse) to select the top-k chunks.
  - **Grounded Generation (`basic_rag/llm.py`)**: Passes the fused top-k chunks to `gpt-4o-mini` for a grounded, cited answer.

---

## Project Structure

```text
.
├── basic_rag/
│   ├── data/                   # Biographical knowledge-base text files
│   ├── docs/                   # Phase 1–4 implementation notes & architecture diagram
│   │   ├── ARCHITECTURE.md
│   │   ├── Phase1Implementation.MD
│   │   ├── Phase2Implementation.MD
│   │   ├── Phase3Implementation.MD
│   │   └── Phase4Implementation.MD
│   ├── loader.py               # Phase 1: Document loader
│   ├── cleaning.py             # Phase 1 & 3: Text cleaning, chunking, and BM25 tokenization
│   ├── embeddings.py           # Phase 1 & 2: OpenAI dense embedding generation
│   ├── sparse_embeddings.py    # Phase 3: BM25 sparse vector generation (TF + doc-length norm)
│   ├── vector_store.py         # Phase 1–3: Qdrant Cloud collection (dense + sparse) & upserts
│   ├── indexing_pipeline.py    # Phase 1 & 3: Indexing CLI orchestrator
│   ├── retriever.py            # Phase 2–4: Dense, sparse BM25 & hybrid RRF Qdrant retrieval
│   ├── llm.py                  # Phase 2 & 4: Grounded prompt & OpenAI chat completion
│   └── querying_pipeline.py    # Phase 2–4: Interactive / single-shot Q&A CLI (--mode hybrid|dense|sparse)
├── requirements.txt            # Core Python dependencies
└── .gitignore
```

---

## Setup & Usage

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables**:
   Create `basic_rag/.env` with your credentials:
   ```env
   QDRANT_URL=your_qdrant_cloud_url
   QDRANT_API_KEY=your_qdrant_api_key
   QDRANT_COLLECTION_NAME=people_rag
   QDRANT_HYBRID_COLLECTION_NAME=people_hybrid
   OPENAI_API_KEY=your_openai_api_key
   ```

3. **Run `basic_rag`**:
   ```bash
   # Phase 1 & 3: Index documents (dense + BM25 sparse vectors) into Qdrant Cloud
   python basic_rag/indexing_pipeline.py

   # Phase 4: Hybrid search (60% dense + 40% sparse via Weighted RRF) + OpenAI LLM (default, LLM output only)
   python basic_rag/querying_pipeline.py "when was sam altman born"

   # Phase 4: Hybrid search showing retrieved chunks, dense/sparse ranks & RRF scores + LLM answer
   python basic_rag/querying_pipeline.py --show-chunks "when was sam altman born"

   # Phase 3: Sparse BM25 retrieval (prints retrieved chunks & scores only)
   python basic_rag/querying_pipeline.py --mode sparse --top-k 3 "when was sam altman born"

   # Phase 2: Dense RAG Q&A with OpenAI LLM
   python basic_rag/querying_pipeline.py --mode dense --show-chunks "What did Sam Altman do at Y Combinator?"
   ```
