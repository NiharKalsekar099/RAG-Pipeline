"""Qdrant Cloud storage helpers for creating the 'people' collection and upserting chunks."""

import os
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from cleaning import TextChunk
from embeddings import VECTOR_SIZE
from sparse_embeddings import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME

DEFAULT_COLLECTION_NAME = "people"
DEFAULT_HYBRID_COLLECTION_NAME = "people_hybrid"


def get_qdrant_client(
    url: str | None = None,
    api_key: str | None = None,
) -> QdrantClient:
    """Initialize a Qdrant Cloud client from explicit args or environment variables."""
    resolved_url = url or os.getenv("QDRANT_URL")
    resolved_key = api_key or os.getenv("QDRANT_API_KEY")
    if not resolved_url or not resolved_key:
        raise ValueError("Missing QDRANT_URL or QDRANT_API_KEY in environment or basic_rag/.env")
    return QdrantClient(url=resolved_url, api_key=resolved_key)


def ensure_collection(
    client: QdrantClient,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    vector_size: int = VECTOR_SIZE,
    enable_sparse: bool = False,
) -> None:
    """Create the target Qdrant collection and 'person' payload index if missing."""
    if not client.collection_exists(collection_name=collection_name):
        if enable_sparse:
            print(
                f"Creating hybrid collection '{collection_name}' "
                f"(dense={vector_size} Cosine, sparse=BM25/IDF)..."
            )
            client.create_collection(
                collection_name=collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: VectorParams(size=vector_size, distance=Distance.COSINE)
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: SparseVectorParams(modifier=Modifier.IDF)
                },
            )
        else:
            print(f"Creating collection '{collection_name}' (size={vector_size}, distance=Cosine)...")
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
    else:
        print(f"Collection '{collection_name}' already exists.")

    client.create_payload_index(
        collection_name=collection_name,
        field_name="person",
        field_schema=PayloadSchemaType.KEYWORD,
    )


def build_point_id(source_file: str, chunk_index: int) -> str:
    """Deterministic UUIDv5 so re-running Phase 1 updates existing points without duplicates."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{source_file}:{chunk_index}"))


def upsert_chunks(
    client: QdrantClient,
    chunks: list[TextChunk],
    vectors: list[list[float]],
    collection_name: str = DEFAULT_COLLECTION_NAME,
    batch_size: int = 100,
    sparse_vectors: list[SparseVector] | None = None,
) -> int:
    """Upsert chunk dense (and optional sparse) vectors and metadata into Qdrant Cloud."""
    if len(chunks) != len(vectors):
        raise ValueError(f"Chunk count ({len(chunks)}) does not match vector count ({len(vectors)})")
    if sparse_vectors is not None and len(chunks) != len(sparse_vectors):
        raise ValueError(
            f"Chunk count ({len(chunks)}) does not match sparse vector count ({len(sparse_vectors)})"
        )

    points = [
        PointStruct(
            id=build_point_id(chunk.source_file, chunk.chunk_index),
            vector=(
                {DENSE_VECTOR_NAME: vector, SPARSE_VECTOR_NAME: sparse_vectors[i]}
                if sparse_vectors is not None
                else vector
            ),
            payload={
                "person": chunk.person,
                "source_file": chunk.source_file,
                "section": chunk.section,
                "chunk_index": chunk.chunk_index,
                "char_count": chunk.char_count,
                "text": chunk.text,
            },
        )
        for i, (chunk, vector) in enumerate(zip(chunks, vectors))
    ]

    for start in range(0, len(points), batch_size):
        client.upsert(
            collection_name=collection_name,
            points=points[start : start + batch_size],
        )

    return len(points)
