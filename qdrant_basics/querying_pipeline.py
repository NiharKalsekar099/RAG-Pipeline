"""Querying pipeline: embeds a user search query and retrieves matching menu items from Qdrant Cloud."""

import os
import sys
from dotenv import load_dotenv
from fastembed import TextEmbedding
from qdrant_client import QdrantClient

# Load environment variables from the .env file in the current directory
load_dotenv()

# Read Qdrant Cloud connection details and target collection name from environment variables
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "rag_demo")

# Must match the exact embedding model used during indexing
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def search_menu(query_text: str, top_k: int = 3, score_threshold: float = 0.55) -> None:
    """Embed the query text and return the top_k most similar menu items from Qdrant Cloud."""
    # Validate that Qdrant credentials are present
    if not QDRANT_URL or not QDRANT_API_KEY:
        raise ValueError("Missing QDRANT_URL or QDRANT_API_KEY in .env")

    # Initialize the Qdrant Cloud client
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    # Load the local fastembed model to convert the user's question into a 384-dim vector
    embedder = TextEmbedding(model_name=EMBEDDING_MODEL)
    query_vector = next(embedder.embed([query_text])).tolist()

    # Query Qdrant Cloud using Cosine similarity (configured on the collection)
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        score_threshold=score_threshold,
        with_payload=True,
    )

    # Print the ranked results with similarity scores and menu details
    print(f"\nTop {len(response.points)} matches for: '{query_text}'\n" + "-" * 50)
    if not response.points:
        print(f"No matches found with similarity >= {score_threshold:.2f}.\n")
        return
    for rank, hit in enumerate(response.points, start=1):
        payload = hit.payload or {}
        print(
            f"{rank}. {payload.get('name')} ({payload.get('category')}, {payload.get('price')}) "
            f"[score: {hit.score:.4f}]"
        )
        print(f"   {payload.get('description')}\n")


def main() -> None:
    # Accept query from command-line arguments if provided, otherwise prompt the user
    if len(sys.argv) > 1:
        query_text = " ".join(sys.argv[1:]).strip()
    else:
        query_text = input("Enter your menu search query:  ").strip()

    if not query_text:
        print("Empty query. Exiting.")
        return

    search_menu(query_text, top_k=3)


if __name__ == "__main__":
    main()
