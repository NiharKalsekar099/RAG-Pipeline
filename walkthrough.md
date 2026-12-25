# Walkthrough: Qdrant Cloud Indexing & Querying Pipelines

## Changes Made
- **`.env`**: Updated from `KEY:VALUE` to standard `KEY=VALUE` format (`QDRANT_API_KEY`, `QDRANT_URL`, `QDRANT_COLLECTION_NAME=rag_demo`).
- **[requirements.txt](requirements.txt)**: Added `qdrant-client>=1.12.0`, `fastembed>=0.4.0`, and `python-dotenv>=1.0.0`.
- **[indexing_pipeline.py](qdrant_basics/indexing_pipeline.py)**:
  - Connects to Qdrant Cloud and creates the `rag_demo` collection (`384` dimensions, `Cosine` distance) if it does not already exist.
  - Parses the 30 `menu_items` from [data.txt](qdrant_basics/data.txt) using `ast.literal_eval`.
  - Embeds each item locally using `BAAI/bge-small-en-v1.5` (`fastembed`, no API key required) and upserts `PointStruct` records with `name`, `description`, `price`, `category`, and `text` payloads.
  - Verifies storage immediately via `client.count(...)` and `client.scroll(..., limit=5)`.
  - Includes inline comments explaining each step.
- **[querying_pipeline.py](qdrant_basics/querying_pipeline.py)**:
  - Connects to Qdrant Cloud, embeds a natural-language query using `BAAI/bge-small-en-v1.5`, and queries `rag_demo` with `client.query_points(...)`.
  - Prints the top-3 matching menu items with cosine similarity scores and payloads.
  - Includes inline comments explaining each step.

---

## Verification & Results

### 1. Indexing & Storage Check (`python indexing_pipeline.py`)
- Collection `rag_demo` (`size=384`, `distance=Cosine`) created on Qdrant Cloud.
- All **30** items from `data.txt` embedded and upserted.
- `client.count(exact=True)` returned **`30`**, and `client.scroll(limit=5)` read back:
  - `ID 1: Pad Thai with Tofu | $13.95 | Noodles`
  - `ID 2: Grilled Salmon Fillet | $24.50 | Seafood Entrees`
  - `ID 3: Mushroom Risotto | $16.75 | Vegetarian`
  - `ID 4: Bibimbap Bowl | $14.50 | Korean Bowls`
  - `ID 5: Falafel Wrap | $11.25 | Mediterranean`

### 2. Querying Check (`python querying_pipeline.py "creamy risotto with mushrooms"`)
Returned top 3 matches:
1. `Mushroom Risotto (Vegetarian, $16.75)` — score `0.8489`
2. `Scallop Risotto (Seafood Specials, $26.50)` — score `0.7633`
3. `Portobello Mushroom Steak (Vegan Entrees, $14.95)` — score `0.7305`
