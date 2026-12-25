"""Phase 1 Indexing Pipeline: load, clean, chunk, embed (OpenAI 1536-dim), and store in Qdrant."""

import argparse
import os
from pathlib import Path
from dotenv import load_dotenv

from cleaning import TextChunk, chunk_document, clean_for_bm25, clean_text
from embeddings import EMBEDDING_MODEL, VECTOR_SIZE, create_embeddings, format_embedding_input
from loader import load_documents
from sparse_embeddings import create_sparse_embeddings
from vector_store import (
    DEFAULT_HYBRID_COLLECTION_NAME,
    ensure_collection,
    get_qdrant_client,
    upsert_chunks,
)

ENV_PATH = Path(__file__).resolve().parent / ".env"


def prepare_chunks() -> list[TextChunk]:
    """Load raw documents, clean Wikipedia artifacts, and split into section-aware chunks."""
    documents = load_documents()
    all_chunks: list[TextChunk] = []

    for doc in documents:
        cleaned = clean_text(doc.content)
        doc_chunks = chunk_document(cleaned, person=doc.person, source_file=doc.source_file)
        print(f"  - {doc.source_file} ({doc.person}): {len(doc_chunks)} chunks")
        all_chunks.extend(doc_chunks)

    return all_chunks


def print_dry_run_summary(chunks: list[TextChunk]) -> None:
    """Display chunk statistics and a sample payload without calling external APIs."""
    lengths = [c.char_count for c in chunks]
    avg_len = sum(lengths) / len(lengths) if lengths else 0
    print(
        f"\n[Dry Run] Total chunks: {len(chunks)} | "
        f"min={min(lengths, default=0)} | max={max(lengths, default=0)} | avg={avg_len:.0f} chars"
    )
    if chunks:
        sample = chunks[0]
        print("\n[Dry Run] Sample contextualized embedding input:")
        print("-" * 50)
        sample_input = format_embedding_input(sample.person, sample.section, sample.text)
        print(sample_input[:300] + "...")
        print("-" * 50)
        bm25_tokens = clean_for_bm25(sample_input)
        print(f"[Dry Run] Sample BM25 tokens ({len(bm25_tokens)} tokens): {bm25_tokens[:15]}")


def verify_qdrant_storage(collection_name: str) -> None:
    """Print total point count and sample stored payloads from Qdrant Cloud."""
    client = get_qdrant_client()
    count_result = client.count(collection_name=collection_name, exact=True)
    print(f"\n[Verification] Total points in '{collection_name}': {count_result.count}")

    records, _ = client.scroll(collection_name=collection_name, limit=5, with_payload=True)
    print("[Verification] Sample stored records:")
    for record in records:
        payload = record.payload or {}
        print(
            f"  - {payload.get('person')} | section='{payload.get('section')}' "
            f"| chunk={payload.get('chunk_index')} | chars={payload.get('char_count')}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 RAG Indexing Pipeline")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run loading, cleaning, and chunking locally without calling OpenAI or Qdrant.",
    )
    args = parser.parse_args()

    load_dotenv(dotenv_path=ENV_PATH)
    collection_name = os.getenv("QDRANT_HYBRID_COLLECTION_NAME", DEFAULT_HYBRID_COLLECTION_NAME)

    print("Step 1-3: Loading, cleaning, and chunking documents...")
    chunks = prepare_chunks()

    if args.dry_run:
        print_dry_run_summary(chunks)
        return

    print(f"\nStep 4a: Creating {VECTOR_SIZE}-dim dense embeddings with '{EMBEDDING_MODEL}'...")
    embedding_inputs = [
        format_embedding_input(c.person, c.section, c.text) for c in chunks
    ]
    vectors = create_embeddings(embedding_inputs)
    print(f"Generated {len(vectors)} dense embeddings.")

    print("\nStep 4b: Creating BM25 sparse vectors (TF saturation + doc-length normalization)...")
    sparse_vectors = create_sparse_embeddings(embedding_inputs)
    print(f"Generated {len(sparse_vectors)} sparse vectors.")

    print(f"\nStep 5: Upserting into Qdrant hybrid collection '{collection_name}'...")
    qdrant = get_qdrant_client()
    ensure_collection(
        qdrant,
        collection_name=collection_name,
        vector_size=VECTOR_SIZE,
        enable_sparse=True,
    )
    upserted = upsert_chunks(
        qdrant,
        chunks,
        vectors,
        collection_name=collection_name,
        sparse_vectors=sparse_vectors,
    )
    print(f"Upserted {upserted} points.")

    verify_qdrant_storage(collection_name)


if __name__ == "__main__":
    main()
