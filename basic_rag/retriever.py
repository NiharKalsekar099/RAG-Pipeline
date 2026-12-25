"""Query embedding and vector retrieval from Qdrant Cloud."""

from dataclasses import dataclass

from embeddings import create_embeddings
from sparse_embeddings import SPARSE_VECTOR_NAME, create_sparse_query_vector
from vector_store import DEFAULT_COLLECTION_NAME, DEFAULT_HYBRID_COLLECTION_NAME, get_qdrant_client

DEFAULT_TOP_K = 5
DEFAULT_SCORE_THRESHOLD = 0.35


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved knowledge-base chunk with its metadata and similarity score."""

    person: str
    section: str
    source_file: str
    chunk_index: int
    text: str
    score: float


def retrieve_relevant_chunks(
    query_text: str,
    top_k: int = DEFAULT_TOP_K,
    score_threshold: float | None = DEFAULT_SCORE_THRESHOLD,
    collection_name: str | None = None,
    mode: str = "dense",
) -> list[RetrievedChunk]:
    """Retrieve the top_k matching chunks using 'dense' or 'sparse' (BM25) search."""
    client = get_qdrant_client()

    if mode == "sparse":
        target_collection = collection_name or DEFAULT_HYBRID_COLLECTION_NAME
        query_sparse = create_sparse_query_vector(query_text)
        if not query_sparse.indices:
            return []
        response = client.query_points(
            collection_name=target_collection,
            query=query_sparse,
            using=SPARSE_VECTOR_NAME,
            limit=top_k,
            with_payload=True,
        )
    elif mode == "dense":
        target_collection = collection_name or DEFAULT_COLLECTION_NAME
        query_vector = create_embeddings([query_text])[0]
        response = client.query_points(
            collection_name=target_collection,
            query=query_vector,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
        )
    else:
        raise ValueError(f"Unsupported retrieval mode: {mode!r}. Expected 'dense' or 'sparse'.")

    chunks: list[RetrievedChunk] = []
    for hit in response.points:
        payload = hit.payload or {}
        chunks.append(
            RetrievedChunk(
                person=str(payload.get("person", "Unknown")),
                section=str(payload.get("section", "Unknown")),
                source_file=str(payload.get("source_file", "Unknown")),
                chunk_index=int(payload.get("chunk_index", -1)),
                text=str(payload.get("text", "")),
                score=float(hit.score),
            )
        )

    return chunks
