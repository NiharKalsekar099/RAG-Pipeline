# RAG Pipeline

Hands-on Retrieval-Augmented Generation (RAG) implementations built with Python, **Qdrant Cloud**, local embeddings (`fastembed`), and **OpenAI** (`text-embedding-3-small` & `gpt-4o-mini`).

---

## What Has Been Built

### 1. `qdrant_basics/` — Minimal Qdrant Cloud Pipeline
A lightweight introduction to vector indexing and semantic search with Qdrant Cloud (no OpenAI API key required):
- **Indexing (`qdrant_basics/indexing_pipeline.py`)**: Parses 30 restaurant menu items from `qdrant_basics/data.txt`, generates 384-dimensional embeddings locally using `BAAI/bge-small-en-v1.5` (`fastembed`), creates the `rag_demo` Cosine collection in Qdrant Cloud, and upserts points with structured metadata (`name`, `description`, `price`, `category`, `text`).
- **Querying (`qdrant_basics/querying_pipeline.py`)**: Embeds natural-language queries with `BAAI/bge-small-en-v1.5` and retrieves top matching dishes from Qdrant Cloud via `query_points`.

### 2. `basic_rag/` — End-to-End Modular RAG Pipeline
A two-phase RAG system over biographical Wikipedia text files (`altman.txt`, `musk.txt`, `dario.txt` in `basic_rag/data/`):

- **Phase 1 — Indexing Pipeline (`basic_rag/indexing_pipeline.py`)**:
  - **Document Loading (`basic_rag/loader.py`)**: Loads raw `.txt` files and maps them to canonical person names (`Sam Altman`, `Elon Musk`, `Dario Amodei`).
  - **Cleaning & Chunking (`basic_rag/cleaning.py`)**: Strips Wikipedia formatting artifacts (citations, media/UI markers) and splits text into section-aware chunks with configurable size and overlap.
  - **Embeddings (`basic_rag/embeddings.py`)**: Generates 1536-dimensional embeddings using OpenAI `text-embedding-3-small` with contextualized person/section prefixes.
  - **Vector Storage (`basic_rag/vector_store.py`)**: Initializes the Qdrant Cloud collection and upserts chunk vectors and metadata (supports `--dry-run`).

- **Phase 2 — Querying & Generation Pipeline (`basic_rag/querying_pipeline.py`)**:
  - **Retrieval (`basic_rag/retriever.py`)**: Embeds user queries and retrieves top-k relevant chunks from Qdrant Cloud using a cosine similarity score threshold.
  - **Grounded Generation (`basic_rag/llm.py`)**: Formats retrieved chunks into a grounded prompt and generates answers with OpenAI `gpt-4o-mini`, including inline source citations (`[Person — Section, chunk N]`) and fallback handling when context is insufficient.
  - **CLI Interface (`basic_rag/querying_pipeline.py`)**: Supports both interactive Q&A loops and single-shot CLI queries with `--top-k`, `--threshold`, and `--show-sources` options.

---

## Project Structure

```text
.
├── basic_rag/
│   ├── data/                   # Biographical knowledge-base text files
│   ├── loader.py               # Phase 1: Document loader
│   ├── cleaning.py             # Phase 1: Text cleaning & section-aware chunking
│   ├── embeddings.py           # Phase 1 & 2: OpenAI embedding generation
│   ├── vector_store.py         # Phase 1 & 2: Qdrant Cloud collection & upsert helpers
│   ├── indexing_pipeline.py    # Phase 1: Indexing CLI orchestrator
│   ├── retriever.py            # Phase 2: Query embedding & Qdrant retrieval
│   ├── llm.py                  # Phase 2: Grounded prompt & OpenAI chat completion
│   ├── querying_pipeline.py    # Phase 2: Interactive / single-shot Q&A CLI
│   ├── Phase1Implementation.MD # Phase 1 design notes
│   ├── Phase2Implementation.MD # Phase 2 design notes
│   └── README.MD               # Basic RAG phase checklist
├── qdrant_basics/
│   ├── data.txt                # 30 restaurant menu items dataset
│   ├── indexing_pipeline.py    # Local fastembed + Qdrant Cloud indexing script
│   └── querying_pipeline.py    # Local fastembed + Qdrant Cloud search script
├── requirements.txt            # Core Python dependencies
├── implementation.md           # qdrant_basics implementation plan
├── walkthrough.md              # qdrant_basics walkthrough & verification notes
└── .gitignore
```

---

## Setup & Usage

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *(For `qdrant_basics/`, also install `fastembed>=0.4.0` if not already installed.)*

2. **Configure environment variables**:
   Create `.env` (for `qdrant_basics/`) and/or `basic_rag/.env` (for `basic_rag/`) with your credentials:
   ```env
   QDRANT_URL=your_qdrant_cloud_url
   QDRANT_API_KEY=your_qdrant_api_key
   QDRANT_COLLECTION_NAME=people_rag
   OPENAI_API_KEY=your_openai_api_key   # Required for basic_rag
   ```

3. **Run `basic_rag`**:
   ```bash
   # Phase 1: Index documents into Qdrant Cloud
   python basic_rag/indexing_pipeline.py

   # Phase 2: Query interactively or with a single question
   python basic_rag/querying_pipeline.py "What did Sam Altman do at Y Combinator?" --show-sources
   ```
