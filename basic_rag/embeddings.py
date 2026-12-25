"""OpenAI embedding generation with contextualized Person + Section prefixes."""

import os
from openai import OpenAI

EMBEDDING_MODEL = "text-embedding-3-small"
VECTOR_SIZE = 1536
DEFAULT_BATCH_SIZE = 50


def format_embedding_input(person: str, section: str, text: str) -> str:
    """Prefix chunk text with person and section so pronouns resolve in vector space."""
    return f"{person} — {section}\n\n{text}"


def create_embeddings(
    texts: list[str],
    api_key: str | None = None,
    model: str = EMBEDDING_MODEL,
    dimensions: int = VECTOR_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[list[float]]:
    """Generate embeddings for a list of strings in batches via OpenAI."""
    resolved_key = api_key or os.getenv("OPENAI_API_KEY")
    if not resolved_key:
        raise ValueError("Missing OPENAI_API_KEY in environment or basic_rag/.env")

    client = OpenAI(api_key=resolved_key)
    all_vectors: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = client.embeddings.create(
            model=model,
            input=batch,
            dimensions=dimensions,
        )
        # Preserve input order using response index
        ordered = sorted(response.data, key=lambda item: item.index)
        for item in ordered:
            if len(item.embedding) != dimensions:
                raise ValueError(
                    f"Expected {dimensions}-dim embedding, got {len(item.embedding)}"
                )
            all_vectors.append(item.embedding)

    return all_vectors
