# Minimal Qdrant Cloud Indexing & Querying Pipelines (`data.txt` Menu Dataset)

## Goal Description
Build two separate, well-commented Python pipeline scripts connected to your **Qdrant Cloud** cluster—with **no OpenAI API key required**:
1. **Indexing Pipeline (`indexing_pipeline.py`):**
   - Parses the 30 restaurant menu items from [`qdrant_basics/data.txt`](qdrant_basics/data.txt) (`menu_items = [(name, description, price, category), ...]`).
   - Connects to Qdrant Cloud using credentials in `.env`.
   - Automatically creates a `384`-dimension `Cosine` collection (`rag_demo`) if it does not already exist.
   - Embeds each menu item locally using **`BAAI/bge-small-en-v1.5`** (`384` dimensions via `fastembed`).
   - Upserts each item into Qdrant Cloud with structured metadata (`name`, `description`, `price`, `category`, `text`).
   - Immediately verifies storage by printing `client.count(...)` and `client.scroll(..., limit=5)` so you can confirm the data is stored properly.
2. **Querying Pipeline (`querying_pipeline.py`):**
   - Connects to Qdrant Cloud and loads `BAAI/bge-small-en-v1.5`.
   - Prompts for a natural-language query (e.g., `"spicy Thai soup with shrimp"` or `"vegan curry"`).
   - Searches Qdrant Cloud via `query_points` (Cosine similarity) and prints the top matching dishes with scores, prices, categories, and descriptions.

> [!NOTE]
> Every section and key line in both `indexing_pipeline.py` and `querying_pipeline.py` will include clear inline comments explaining what the code does.

---

## Proposed Changes

```mermaid
flowchart LR
    subgraph Indexing ["1. indexing_pipeline.py"]
        A["data.txt (30 menu_items)"] --> B["Parse tuples via ast.literal_eval"]
        B --> C["fastembed: BAAI/bge-small-en-v1.5 (384-dim)"]
        C --> D["Create collection if missing (384, Cosine)"]
        D --> E["Upsert points + Verify (count & scroll)"]
    end

    E --> Q[(Qdrant Cloud: rag_demo)]

    subgraph Querying ["2. querying_pipeline.py"]
        F[User Search Query] --> G["fastembed: BAAI/bge-small-en-v1.5 (384-dim)"]
        G --> H["query_points (Cosine Top-K)"]
        H --> I[Matching Menu Items & Scores]
    end

    Q --> H
```

### Configuration & Dependencies

#### `.env` & [requirements.txt](requirements.txt)
- `.env` holds `QDRANT_API_KEY`, `QDRANT_URL`, and `QDRANT_COLLECTION_NAME=rag_demo`.
- [`requirements.txt`](requirements.txt) specifies `qdrant-client>=1.12.0`, `fastembed>=0.4.0`, and `python-dotenv>=1.0.0`.

---

### Indexing Pipeline

#### [NEW] indexing_pipeline.py
- **Load environment:** `load_dotenv()` reads `QDRANT_URL`, `QDRANT_API_KEY`, and `QDRANT_COLLECTION_NAME`.
- **Parse `data.txt`:** Strips the `menu_items =` assignment and safely parses the Python list of `(name, description, price, category)` tuples using `ast.literal_eval`.
- **Create collection if missing:** Uses `client.collection_exists(collection_name)` and `client.create_collection(..., vectors_config=VectorParams(size=384, distance=Distance.COSINE))`.
- **Embed & Upsert:** Formats each item as `"{name} ({category}, {price}): {description}"`, generates `384`-dim embeddings with `TextEmbedding("BAAI/bge-small-en-v1.5")`, and upserts `PointStruct` records (using deterministic integer IDs `1..30` so re-running updates cleanly without duplicates).
- **Verify storage:** Calls `client.count(...)` and `client.scroll(..., limit=5)` to display the stored count and sample records from Qdrant Cloud.
- Fully commented line-by-line / block-by-block.

---

### Querying Pipeline

#### [NEW] querying_pipeline.py
- **Load environment & model:** Connects to Qdrant Cloud and loads `TextEmbedding("BAAI/bge-small-en-v1.5")`.
- **Query input:** Accepts a query from CLI arguments or interactive `input()`.
- **Vector search:** Embeds the query into a `384`-dim vector and calls `client.query_points(collection_name=..., query=..., limit=3)`.
- **Display results:** Prints rank, cosine similarity score, dish name, price, category, and description.
- Fully commented line-by-line / block-by-block.

---

## Verification Plan

### Automated / CLI Verification
1. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. Run the indexing pipeline:
   ```powershell
   python indexing_pipeline.py
   ```
   Expected output: Collection `rag_demo` created/verified (`384` dims, `Cosine`), all 30 menu items embedded and upserted, `count = 30`, and sample scrolled records printed.
3. Run the querying pipeline with a test query (e.g. `"creamy pasta or risotto with mushrooms"`):
   ```powershell
   python querying_pipeline.py
   ```
   Expected output: Top 3 matching menu items (e.g. `Mushroom Risotto`) with similarity scores and payloads.

### Manual Verification
- Open **Qdrant Cloud Dashboard** -> **Collections** -> `rag_demo` -> **Points** to visually confirm 30 points with `name`, `description`, `price`, and `category` payloads.
