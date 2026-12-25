# Phase 2 Implementation Plan (`basic_rag`)

## Goal Description

Build **Phase 2 (Querying & Generation Pipeline)** for `basic_rag`. Given a user question, the pipeline embeds the query using OpenAI `text-embedding-3-small` (matching Phase 1's 1536-dim space), retrieves the most relevant chunks from the Qdrant Cloud collection (`people_rag`), formats those chunks with their metadata (`person`, `section`, `chunk_index`, `score`), passes them with the query to an OpenAI chat model, and prints a grounded final answer.

```mermaid
flowchart LR
    A["User Query"] --> B["1. Embed Query (embeddings.py)"]
    B --> C["2. Retrieve Top-K Chunks (retriever.py / Qdrant)"]
    C --> D["3. Build Grounded Prompt (llm.py)"]
    D --> E["4. OpenAI Chat Completion"]
    E --> F["Final Answer + Sources"]
```

---

## User Review Required

> [!NOTE]
> **Reusing Phase 1 Modules**:
> Phase 2 will reuse [embeddings.py](../embeddings.py) (`create_embeddings`, `EMBEDDING_MODEL`, `VECTOR_SIZE`) and [vector_store.py](../vector_store.py) (`get_qdrant_client`, `DEFAULT_COLLECTION_NAME`), and read `OPENAI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, and `QDRANT_COLLECTION_NAME` (`people_rag`) from `basic_rag/.env`.

---

## Confirmed Design Decisions

- **LLM Model**: `gpt-4o-mini`
- **Retrieval**: `top_k = 5`, `score_threshold = 0.35` (skip LLM call if 0 chunks match)
- **Person Filter**: None (search across all 3 people)
- **Grounding & Citations**: Strictly restricted to retrieved chunks, with source citations (`Person — Section, chunk N`) and optional `--show-sources` debug output
- **CLI Mode**: Interactive loop (`Ask a question (or 'exit'):`) when run without arguments, with optional positional query support for single-shot runs/testing

---

## Proposed Changes

### Phase 2 Modular Structure

Following Phase 1's modular layout, each responsibility gets its own file inside `basic_rag/`:

- [retriever.py](../retriever.py) — embeds the query and retrieves top-k matching chunks from Qdrant
- [llm.py](../llm.py) — formats retrieved chunks into a grounded prompt and calls OpenAI Chat Completions
- [querying_pipeline.py](../querying_pipeline.py) — CLI entrypoint tying retrieval and generation together

---

#### [NEW] [retriever.py](../retriever.py) (Steps 1–2: Query Embedding & Vector DB Retrieval)

- Define a `RetrievedChunk` dataclass holding `person`, `section`, `source_file`, `chunk_index`, `text`, and `score`.
- `retrieve_relevant_chunks(query_text, top_k=5, score_threshold=0.35, collection_name=...) -> list[RetrievedChunk]`:
  1. Embed `query_text` using `create_embeddings([query_text])[0]` from `embeddings.py` (exact same `text-embedding-3-small`, 1536-dim space).
  2. Call `client.query_points(collection_name=..., query=query_vector, limit=top_k, score_threshold=score_threshold, with_payload=True)`.
  3. Map each scored point into a `RetrievedChunk`.

---

#### [NEW] [llm.py](../llm.py) (Steps 3–4: Prompt Assembly & LLM Response Generation)

- Define `DEFAULT_CHAT_MODEL = "gpt-4o-mini"` and `SYSTEM_PROMPT`:
  ```text
  You are a helpful assistant answering questions about Sam Altman, Elon Musk, and Dario Amodei.
  Answer ONLY using the provided context excerpts. If the context does not contain enough information,
  say "I don't have enough information in the provided knowledge base to answer that."
  Cite the person and section name when relevant.
  ```
- `format_context(chunks: list[RetrievedChunk]) -> str`:
  Formats each chunk clearly for the LLM:
  ```text
  [Source 1 | Sam Altman — OpenAI | score: 0.6231]
  <chunk text>
  ```
- `generate_answer(query_text: str, chunks: list[RetrievedChunk], model: str = DEFAULT_CHAT_MODEL) -> str`:
  1. If `chunks` is empty, return a clear fallback message without wasting an LLM call.
  2. Call `OpenAI(api_key=...).chat.completions.create(model=model, temperature=0.2, messages=[system, user])`.
  3. Return the assistant's response text.

---

#### [NEW] [querying_pipeline.py](../querying_pipeline.py) (CLI Orchestrator)

- Loads `basic_rag/.env`.
- Parses CLI arguments:
  - Positional `query` (optional; if omitted, enters the interactive loop `Ask a question (or 'exit'):`)
  - `--top-k` (default `5`)
  - `--threshold` (default `0.35`)
  - `--show-sources` (prints retrieved chunk headers, scores, and snippets)
- Runs `retrieve_relevant_chunks(...)` → `generate_answer(...)` and prints the final answer along with cited sources.

---

## Verification Plan

### Automated Tests
1. **Syntax & import check**:
   ```powershell
   python -m py_compile basic_rag/retriever.py basic_rag/llm.py basic_rag/querying_pipeline.py
   ```
2. **In-domain single-person query**:
   ```powershell
   python basic_rag/querying_pipeline.py "Where did Dario Amodei work before OpenAI?" --show-sources
   ```
3. **Cross-person comparison query**:
   ```powershell
   python basic_rag/querying_pipeline.py "How are Sam Altman and Elon Musk connected to OpenAI?" --show-sources
   ```
4. **Out-of-domain / threshold fallback query**:
   ```powershell
   python basic_rag/querying_pipeline.py "What is the recipe for chocolate cake?" --show-sources
   ```
   Verify it returns 0 chunks (or refuses to hallucinate) cleanly.
5. **Interactive loop check**:
   Run `python basic_rag/querying_pipeline.py` and test asking multiple questions followed by `exit`.
