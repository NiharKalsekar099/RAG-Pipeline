"""Query embedding and vector retrieval from Qdrant Cloud."""

from dataclasses import dataclass

from embeddings import create_embeddings
from vector_store import DEFAULT_COLLECTION_NAME, get_qdrant_client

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
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> list[RetrievedChunk]:
    """Embed the user query and return the top_k matching chunks above score_threshold."""
    query_vector = create_embeddings([query_text])[0]
    client = get_qdrant_client()

    response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=top_k,
        score_threshold=score_threshold,
        with_payload=True,
    )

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
