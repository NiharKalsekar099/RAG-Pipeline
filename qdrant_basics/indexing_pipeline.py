"""Indexing pipeline: loads menu items from data.txt, embeds them, and stores them in Qdrant Cloud."""

import ast
import os
from pathlib import Path
from dotenv import load_dotenv
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# Load environment variables from the .env file in the current directory
load_dotenv()

# Read Qdrant Cloud connection details and target collection name from environment variables
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "rag_demo")

# Use a free, local 384-dimension embedding model (no OpenAI API key needed)
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
VECTOR_SIZE = 384
DATA_FILE = Path(__file__).parent / "data.txt"


def load_menu_items(file_path: Path) -> list[tuple[str, str, str, str]]:
    """Parse the menu_items Python list from data.txt safely."""
    raw_text = file_path.read_text(encoding="utf-8").strip()

    # Strip the leading 'menu_items =' assignment so ast.literal_eval can parse the list literal
    if "=" in raw_text:
        raw_text = raw_text.split("=", 1)[1].strip()

    items = ast.literal_eval(raw_text)
    return items


def main() -> None:
    # Validate that Qdrant credentials are present before making network calls
    if not QDRANT_URL or not QDRANT_API_KEY:
        raise ValueError("Missing QDRANT_URL or QDRANT_API_KEY in .env")

    # Initialize the Qdrant Cloud client
    print(f"Connecting to Qdrant Cloud...")
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    # Create the collection automatically if it does not already exist
    if not client.collection_exists(collection_name=COLLECTION_NAME):
        print(f"Creating collection '{COLLECTION_NAME}' (size={VECTOR_SIZE}, distance=Cosine)...")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
    else:
        print(f"Collection '{COLLECTION_NAME}' already exists.")

    # Load menu items from data.txt
    menu_items = load_menu_items(DATA_FILE)
    print(f"Loaded {len(menu_items)} items from {DATA_FILE.name}.")

    # Build a single searchable text string for each menu item
    texts_to_embed = [
        f"{name} ({category}, {price}): {description}"
        for name, description, price, category in menu_items
    ]

    # Load the local fastembed model (first run downloads ~130 MB and caches it locally)
    print(f"Loading embedding model '{EMBEDDING_MODEL}'...")
    embedder = TextEmbedding(model_name=EMBEDDING_MODEL)

    # Convert every menu item string into a 384-dimensional vector
    print("Generating 384-dimensional embeddings...")
    embeddings = list(embedder.embed(texts_to_embed))

    # Build Qdrant PointStruct objects combining ID, vector, and structured metadata payload
    points = []
    for idx, ((name, description, price, category), vector, full_text) in enumerate(
        zip(menu_items, embeddings, texts_to_embed), start=1
    ):
        points.append(
            PointStruct(
                id=idx,  # Deterministic integer ID (1..N) so re-runs update cleanly without duplicates
                vector=vector.tolist(),  # Convert numpy array to a plain Python list of floats
                payload={
                    "name": name,
                    "description": description,
                    "price": price,
                    "category": category,
                    "text": full_text,
                },
            )
        )

    # Upload (upsert) all points into the Qdrant Cloud collection
    print(f"Upserting {len(points)} points into '{COLLECTION_NAME}'...")
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print("Upsert complete!")

    # --- Storage Verification ---
    # 1. Check total number of points stored in the collection
    count_result = client.count(collection_name=COLLECTION_NAME, exact=True)
    print(f"\n[Verification] Total points in '{COLLECTION_NAME}': {count_result.count}")

    # 2. Read back the first 5 stored records to verify payloads are intact
    records, _ = client.scroll(collection_name=COLLECTION_NAME, limit=5, with_payload=True)
    print("[Verification] Sample stored records:")
    for record in records:
        payload = record.payload or {}
        print(f"  - ID {record.id}: {payload.get('name')} | {payload.get('price')} | {payload.get('category')}")


if __name__ == "__main__":
    main()
