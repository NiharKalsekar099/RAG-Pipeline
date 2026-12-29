"""Query embedding and vector retrieval (dense, sparse BM25, and hybrid RRF) from Qdrant Cloud."""

from dataclasses import dataclass

from embeddings import create_embeddings
from sparse_embeddings import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    create_sparse_query_vector,
)
from vector_store import DEFAULT_COLLECTION_NAME, DEFAULT_HYBRID_COLLECTION_NAME, get_qdrant_client

DEFAULT_TOP_K = 5
DEFAULT_SCORE_THRESHOLD = 0.35
DEFAULT_PREFETCH_K = 10
RRF_K = 60
DEFAULT_DENSE_WEIGHT = 0.60
DEFAULT_SPARSE_WEIGHT = 0.40


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved knowledge-base chunk with its metadata and similarity/RRF score."""

    person: str
    section: str
    source_file: str
    chunk_index: int
    text: str
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None


def _hits_to_chunks(hits: list) -> list[RetrievedChunk]:
    """Convert Qdrant ScoredPoint hits into RetrievedChunk instances."""
    chunks: list[RetrievedChunk] = []
    for hit in hits:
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


def reciprocal_rank_fusion(
    dense_chunks: list[RetrievedChunk],
    sparse_chunks: list[RetrievedChunk],
    top_k: int = DEFAULT_TOP_K,
    c: int = RRF_K,
    dense_weight: float = DEFAULT_DENSE_WEIGHT,
    sparse_weight: float = DEFAULT_SPARSE_WEIGHT,
) -> list[RetrievedChunk]:
    """Fuse dense and sparse ranked lists using Weighted Reciprocal Rank Fusion."""
    fused_scores: dict[tuple[str, int], float] = {}
    chunk_map: dict[tuple[str, int], RetrievedChunk] = {}
    dense_ranks: dict[tuple[str, int], int] = {}
    sparse_ranks: dict[tuple[str, int], int] = {}

    for rank, chunk in enumerate(dense_chunks, start=1):
        key = (chunk.source_file, chunk.chunk_index)
        chunk_map[key] = chunk
        dense_ranks[key] = rank
        fused_scores[key] = fused_scores.get(key, 0.0) + dense_weight / (c + rank)

    for rank, chunk in enumerate(sparse_chunks, start=1):
        key = (chunk.source_file, chunk.chunk_index)
        if key not in chunk_map:
            chunk_map[key] = chunk
        sparse_ranks[key] = rank
        fused_scores[key] = fused_scores.get(key, 0.0) + sparse_weight / (c + rank)

    ranked_keys = sorted(fused_scores.keys(), key=lambda k: fused_scores[k], reverse=True)[:top_k]
    return [
        RetrievedChunk(
            person=chunk_map[key].person,
            section=chunk_map[key].section,
            source_file=chunk_map[key].source_file,
            chunk_index=chunk_map[key].chunk_index,
            text=chunk_map[key].text,
            score=fused_scores[key],
            dense_rank=dense_ranks.get(key),
            sparse_rank=sparse_ranks.get(key),
        )
        for key in ranked_keys
    ]


def retrieve_relevant_chunks(
    query_text: str,
    top_k: int = DEFAULT_TOP_K,
    score_threshold: float | None = DEFAULT_SCORE_THRESHOLD,
    collection_name: str | None = None,
    mode: str = "dense",
    dense_weight: float = DEFAULT_DENSE_WEIGHT,
    sparse_weight: float = DEFAULT_SPARSE_WEIGHT,
    prefetch_k: int = DEFAULT_PREFETCH_K,
) -> list[RetrievedChunk]:
    """Retrieve the top_k matching chunks using 'hybrid' (RRF), 'dense', or 'sparse' search."""
    client = get_qdrant_client()

    if mode == "hybrid":
        target_collection = collection_name or DEFAULT_HYBRID_COLLECTION_NAME
        fetch_limit = max(top_k, prefetch_k)

        query_vector = create_embeddings([query_text])[0]
        dense_response = client.query_points(
            collection_name=target_collection,
            query=query_vector,
            using=DENSE_VECTOR_NAME,
            limit=fetch_limit,
            with_payload=True,
        )
        dense_chunks = _hits_to_chunks(dense_response.points)

        query_sparse = create_sparse_query_vector(query_text)
        if query_sparse.indices:
            sparse_response = client.query_points(
                collection_name=target_collection,
                query=query_sparse,
                using=SPARSE_VECTOR_NAME,
                limit=fetch_limit,
                with_payload=True,
            )
            sparse_chunks = _hits_to_chunks(sparse_response.points)
        else:
            sparse_chunks = []

        return reciprocal_rank_fusion(
            dense_chunks=dense_chunks,
            sparse_chunks=sparse_chunks,
            top_k=top_k,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
        )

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
        return _hits_to_chunks(response.points)

    if mode == "dense":
        target_collection = collection_name or DEFAULT_COLLECTION_NAME
        query_vector = create_embeddings([query_text])[0]
        response = client.query_points(
            collection_name=target_collection,
            query=query_vector,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
        )
        return _hits_to_chunks(response.points)

    raise ValueError(f"Unsupported retrieval mode: {mode!r}. Expected 'hybrid', 'dense', or 'sparse'.")
