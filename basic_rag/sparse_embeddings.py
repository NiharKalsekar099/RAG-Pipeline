"""BM25 sparse vector generation with TF saturation and document-length normalization."""

from collections import Counter
import zlib

from qdrant_client.models import SparseVector

from cleaning import clean_for_bm25

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

# Standard BM25 hyperparameters: TF saturation (k1) and document-length normalization (b)
BM25_K1 = 1.5
BM25_B = 0.75


def token_to_index(token: str) -> int:
    """Map a token deterministically to a non-negative 31-bit integer index."""
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


def _tokens_to_sparse_vector(token_weights: dict[int, float]) -> SparseVector:
    """Convert an index->weight mapping into a sorted Qdrant SparseVector."""
    if not token_weights:
        return SparseVector(indices=[], values=[])
    sorted_items = sorted(token_weights.items(), key=lambda item: item[0])
    return SparseVector(
        indices=[idx for idx, _ in sorted_items],
        values=[float(val) for _, val in sorted_items],
    )


def create_sparse_embeddings(
    texts: list[str],
    k1: float = BM25_K1,
    b: float = BM25_B,
) -> list[SparseVector]:
    """Build BM25-weighted document sparse vectors (TF saturation + length normalization).

    Qdrant's Modifier.IDF multiplies these stored weights by IDF at query time,
    completing the full BM25 scoring formula inside Qdrant's inverted index.
    """
    tokenized_docs = [clean_for_bm25(text) for text in texts]
    non_empty_lengths = [len(tokens) for tokens in tokenized_docs if tokens]
    avgdl = (sum(non_empty_lengths) / len(non_empty_lengths)) if non_empty_lengths else 1.0

    sparse_vectors: list[SparseVector] = []
    for tokens in tokenized_docs:
        dl = len(tokens)
        if dl == 0:
            sparse_vectors.append(SparseVector(indices=[], values=[]))
            continue

        counts = Counter(tokens)
        weights: dict[int, float] = {}
        norm_factor = k1 * (1.0 - b + b * (dl / avgdl))

        for token, tf in counts.items():
            bm25_tf = (tf * (k1 + 1.0)) / (tf + norm_factor)
            idx = token_to_index(token)
            weights[idx] = weights.get(idx, 0.0) + bm25_tf

        sparse_vectors.append(_tokens_to_sparse_vector(weights))

    return sparse_vectors


def create_sparse_query_vector(query_text: str) -> SparseVector:
    """Tokenize a query and build a sparse vector for Qdrant BM25/IDF search."""
    tokens = clean_for_bm25(query_text)
    if not tokens:
        return SparseVector(indices=[], values=[])

    counts = Counter(tokens)
    weights: dict[int, float] = {}
    for token, tf in counts.items():
        idx = token_to_index(token)
        weights[idx] = weights.get(idx, 0.0) + float(tf)

    return _tokens_to_sparse_vector(weights)
