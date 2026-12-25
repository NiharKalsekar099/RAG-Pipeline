# Phase 1 Implementation Plan (`basic_rag`)

## Goal Description

Build **Phase 1 (Indexing Pipeline)** for the `basic_rag` project in `basic_rag/`. This pipeline loads the three biographical knowledge-base files (`altman.txt`, `musk.txt`, `dario.txt`), cleans Wikipedia-style formatting artifacts, splits the text into section-aware chunks, generates **1536-dimensional** embeddings using OpenAI's `text-embedding-3-small` model, and upserts the vectors and structured metadata into a Qdrant Cloud collection named **`people`**.

```mermaid
flowchart LR
    A["basic_rag/data/*.txt"] --> B["1. Document Loader"]
    B --> C["2. Data Cleaning & Formatting"]
    C --> D["3. Section-Aware Chunker"]
    D --> E["4. OpenAI text-embedding-3-small (1536-dim)"]
    E --> F["5. Qdrant Cloud ('people' collection)"]
```

---

## User Review Required

> [!IMPORTANT]
> **Missing Dependency**:
> The `openai` Python package is not currently installed in the environment (`openai: False`). Phase 1 will require `pip install openai` (and adding `openai` to `requirements.txt`).

> [!NOTE]
> **Environment Configuration (`basic_rag/.env`)**:
> `basic_rag/.env` already contains `QDRANT_API_KEY`, `QDRANT_URL`, `QDRANT_COLLECTION_NAME`, and `OPENAI_API_KEY`. The Phase 1 script will explicitly load `Path(__file__).parent / ".env"` so it works whether run from the repo root or from inside `basic_rag/`, and will use `os.getenv("QDRANT_COLLECTION_NAME", "people")`.

---

## Open Questions

Please confirm or adjust these defaults when reviewing the plan:

1. **Chunk size & overlap**: I propose **1,000 characters** max per chunk with **150 characters** overlap, split along section and paragraph boundaries (`\n\n`). Would you like different values?
2. **Data cleaning**: I propose stripping Wikipedia artifacts (`[1]`, `[23]`, `[e]`, `[page needed]`, `ⓘ`, `Main article: ...`, `See also: ...`, `Duration: ...`, `This section is an excerpt from ...edit`) while keeping section headings as metadata. Is that good, or do you want anything preserved?
3. **Embedding input formatting**: Should we embed the raw cleaned chunk text, or prefix it with context like `Sam Altman — OpenAI:\n<chunk_text>` so queries mentioning the person or section retrieve more accurately? (I recommend prefixing the embedding input while storing the clean chunk text in the `text` payload.)

---

## Proposed Changes

### 1. Dependencies

#### [MODIFY] [requirements.txt](../../requirements.txt)
Add `openai`, `qdrant-client`, and `python-dotenv` so project dependencies are documented and reproducible.

---

### 2. Phase 1 Indexing Pipeline (Modular Structure)

Split into focused, readable modules inside `basic_rag/` so each stage has its own file (and `embeddings.py` / `vector_store.py` can be reused directly in Phase 2):

- [loader.py](../loader.py) — loads raw `.txt` documents from `basic_rag/data/`
- [cleaning.py](../cleaning.py) — cleans Wikipedia artifacts and splits into section-aware chunks
- [embeddings.py](../embeddings.py) — creates 1536-dim embeddings via OpenAI `text-embedding-3-small`
- [vector_store.py](../vector_store.py) — initializes the Qdrant `people` collection and upserts vectors + metadata
- [indexing_pipeline.py](../indexing_pipeline.py) — orchestrates the full Phase 1 pipeline (with `--dry-run` support)

#### [NEW] [loader.py](../loader.py) (Step 1: Document Loading)
- Read all `.txt` files from `basic_rag/data/` using `pathlib.Path` with `encoding="utf-8"`.
- Map filenames to canonical person names:
  ```python
  PERSON_MAP = {
      "altman.txt": "Sam Altman",
      "musk.txt": "Elon Musk",
      "dario.txt": "Dario Amodei",
  }
  ```

#### [NEW] [cleaning.py](../cleaning.py) (Steps 2–3: Data Cleaning & Section-Aware Chunking)
Each raw document string goes through a deterministic cleaning function `clean_text(raw: str) -> str`:
1. **Unicode normalization**: `unicodedata.normalize("NFC", raw)` and normalize `\r\n` → `\n`.
2. **Remove Wikipedia citation markers**: Strip `[1]`, `[19][98]`, `[e]`, `[f]`, `[g]`, `[page needed]` via regex `r"\[\d+\]|\[[a-z]\]|\[page needed\]"`.
3. **Remove Wikipedia UI/media artifacts**:
   - Remove `ⓘ` symbol.
   - Remove standalone lines matching:
     - `^Main articles?:.*$`
     - `^See also:.*$`
     - `^This section is an excerpt from .*$`
     - `^Duration: \d+ minute.*$`
     - `^External videos$` / `^video icon .*$`
4. **Whitespace normalization**: Trim trailing spaces per line and collapse 3+ consecutive newlines into `\n\n`.

**Example (Before → After):**
- Before: `Elon Reeve Musk (/ˈiːlɒn/ ⓘ EE-lon; born June 28, 1971) is an industrialist.[1][2]`
- After: `Elon Reeve Musk (/ˈiːlɒn/ EE-lon; born June 28, 1971) is an industrialist.`

#### Step 3: Section-Aware Chunking
Instead of splitting blindly across unrelated topics, `chunk_document(text, person, source_file)` tracks the current section heading:
1. **Section detection**: Short standalone lines (e.g., `<= 60` chars, no ending punctuation like `.` or `:`, title-cased or known headings like `Early life`, `OpenAI`, `Anthropic`, `Personal life`) update `current_section` (defaulting to `"Introduction"` at the start of each file).
2. **Paragraph grouping**: Within each section, paragraphs (`\n\n`) are accumulated up to `CHUNK_SIZE = 1000` characters.
3. **Overlap & long-paragraph fallback**:
   - If a single paragraph exceeds `CHUNK_SIZE`, it is split at sentence boundaries (`. `) or word boundaries with `CHUNK_OVERLAP = 150` characters.
   - Adjacent chunks within the same section carry up to `150` characters of trailing overlap from the previous chunk.
4. **Minimum chunk filter**: Discard tiny stray fragments (e.g., `< 40` characters such as isolated image captions).

#### [NEW] [embeddings.py](../embeddings.py) (Step 4: Create Embeddings — OpenAI `text-embedding-3-small`)
- Load `OPENAI_API_KEY` from `basic_rag/.env` via `load_dotenv(dotenv_path=Path(__file__).parent / ".env")`.
- Initialize `OpenAI(api_key=OPENAI_API_KEY)`.
- **Contextualized Embedding Input** (key design choice):
  > [!IMPORTANT]
  > **Why we prefix `Person — Section` before embedding**:
  > Chunks in the middle of an article often use pronouns (`"he"`, `"the company"`) without repeating the person's name or section topic—for example, *"From November 2014 until October 2015, he worked at the Chinese technology company Baidu."* in `dario.txt`.
  > - **Embedded input (sent to OpenAI)**: `f"{chunk['person']} — {chunk['section']}\n\n{chunk['text']}"` so the 1536-dim vector encodes *who* and *which section* the chunk belongs to.
  > - **Stored payload `text` (saved in Qdrant)**: Only the clean chunk text, avoiding duplicate headers while keeping `person` and `section` as structured metadata fields.
- Call `client.embeddings.create(model="text-embedding-3-small", input=batch, dimensions=1536)` in batches (e.g., 50 chunks per request).
- Verify each returned embedding has length `1536`.

#### [NEW] [vector_store.py](../vector_store.py) (Step 5: Store Embeddings & Metadata in Qdrant `people` Collection)
- Load `QDRANT_URL`, `QDRANT_API_KEY`, and `COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "people")` from `basic_rag/.env`.
- Create collection `COLLECTION_NAME` (`"people"`) if it does not exist:
  ```python
  qdrant.create_collection(
      collection_name=COLLECTION_NAME,
      vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
  )
  ```
- Create a keyword payload index on `"person"` (`PayloadSchemaType.KEYWORD`) so Phase 2 queries can filter by person if desired.
- Upsert `PointStruct` objects with:
  - **Deterministic ID**: `str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{source_file}:{chunk_index}"))` so re-running Phase 1 updates existing points cleanly without duplicates.
  - **Vector**: `1536`-float list from OpenAI.
  - **Metadata Payload**:
    ```json
    {
      "person": "Sam Altman",
      "source_file": "altman.txt",
      "section": "OpenAI",
      "chunk_index": 12,
      "char_count": 842,
      "text": "OpenAI was initially founded as a nonprofit organization..."
    }
    ```

#### [NEW] [indexing_pipeline.py](../indexing_pipeline.py) (Orchestrator)
- Ties together `loader.py` → `cleaning.py` → `embeddings.py` → `vector_store.py`.
- Supports `--dry-run` to run loading, cleaning, and chunking locally without calling OpenAI or Qdrant.

---

## Verification Plan

### Automated Tests
1. **Syntax & import check**:
   ```powershell
   python -m py_compile basic_rag/loader.py basic_rag/cleaning.py basic_rag/embeddings.py basic_rag/vector_store.py basic_rag/indexing_pipeline.py
   ```
2. **Dry-run cleaning & chunking check** (runs locally without needing API calls):
   - Add a `--dry-run` flag to `basic_rag/indexing_pipeline.py` that executes Steps 1–3 and prints per-file chunk counts, min/max/avg character lengths, and sample metadata payloads.
   ```powershell
   python basic_rag/indexing_pipeline.py --dry-run
   ```
3. **End-to-end indexing run**:
   ```powershell
   python basic_rag/indexing_pipeline.py
   ```

### Manual Verification
- Confirm the script prints:
  - Collection `people` created (or already exists) with `size=1536`, `Cosine`.
  - Exact point count stored in Qdrant via `client.count(collection_name="people", exact=True)`.
  - Sample scrolled records showing `person`, `section`, `source_file`, `chunk_index`, and cleaned `text`.
