"""Phase 2 Querying Pipeline: interactive and single-shot RAG Q&A over Qdrant + OpenAI."""

import argparse
import os
from pathlib import Path
from dotenv import load_dotenv

from llm import DEFAULT_CHAT_MODEL, generate_answer
from retriever import (
    DEFAULT_DENSE_WEIGHT,
    DEFAULT_SCORE_THRESHOLD,
    DEFAULT_SPARSE_WEIGHT,
    DEFAULT_TOP_K,
    RetrievedChunk,
    retrieve_relevant_chunks,
)
from vector_store import DEFAULT_COLLECTION_NAME, DEFAULT_HYBRID_COLLECTION_NAME

ENV_PATH = Path(__file__).resolve().parent / ".env"
SHOW_CHUNKS_WITH_ANSWER = False  # Toggle: True = chunks + LLM output, False = LLM output only


def print_retrieved_sources(chunks: list[RetrievedChunk]) -> None:
    """Print retrieved chunk metadata, ranks/scores, and text."""
    print(f"\n[Retrieved {len(chunks)} chunks]")
    print("=" * 60)
    for idx, chunk in enumerate(chunks, start=1):
        rank_info = ""
        if chunk.dense_rank is not None or chunk.sparse_rank is not None:
            d_rank = chunk.dense_rank if chunk.dense_rank is not None else "-"
            s_rank = chunk.sparse_rank if chunk.sparse_rank is not None else "-"
            rank_info = f", dense_rank: {d_rank}, sparse_rank: {s_rank}"
        print(
            f"\n[{idx}] {chunk.person} — {chunk.section} "
            f"(chunk {chunk.chunk_index}, score: {chunk.score:.4f}{rank_info})"
        )
        print("-" * 60)
        print(chunk.text)
    print("\n" + "=" * 60)


def print_sparse_chunks(chunks: list[RetrievedChunk]) -> None:
    """Print retrieved chunks in full for sparse BM25 search."""
    if not chunks:
        print("\nNo matching chunks found for the given query.\n")
        return

    print(f"\n[Sparse BM25 Search — Retrieved {len(chunks)} chunks]")
    print("=" * 60)
    for idx, chunk in enumerate(chunks, start=1):
        print(
            f"\n[{idx}] {chunk.person} — {chunk.section} "
            f"({chunk.source_file}, chunk {chunk.chunk_index}, BM25 score: {chunk.score:.4f})"
        )
        print("-" * 60)
        print(chunk.text)
    print("\n" + "=" * 60 + "\n")


def answer_query(
    query_text: str,
    top_k: int,
    threshold: float,
    collection_name: str,
    model: str,
    show_sources: bool,
    mode: str = "hybrid",
    dense_weight: float = DEFAULT_DENSE_WEIGHT,
    sparse_weight: float = DEFAULT_SPARSE_WEIGHT,
) -> None:
    """Retrieve matching chunks (sparse-only prints chunks; hybrid/dense run RAG + LLM)."""
    chunks = retrieve_relevant_chunks(
        query_text=query_text,
        top_k=top_k,
        score_threshold=None if mode in {"sparse", "hybrid"} else threshold,
        collection_name=collection_name,
        mode=mode,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
    )
    if mode == "sparse":
        print_sparse_chunks(chunks)
        return

    if show_sources:
        print_retrieved_sources(chunks)

    result = generate_answer(
        query_text=query_text,
        chunks=chunks,
        model=model,
        include_sources=show_sources,
    )
    print(f"\n{result}\n")


def run_interactive_loop(
    top_k: int,
    threshold: float,
    collection_name: str,
    model: str,
    show_sources: bool,
    mode: str = "hybrid",
    dense_weight: float = DEFAULT_DENSE_WEIGHT,
    sparse_weight: float = DEFAULT_SPARSE_WEIGHT,
) -> None:
    """Run an interactive Q&A loop until the user types 'exit' or 'quit'."""
    print(f"Interactive RAG Q&A (mode='{mode}', collection='{collection_name}', model='{model}')")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            query_text = input("Ask a question (or 'exit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not query_text:
            continue
        if query_text.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        answer_query(
            query_text=query_text,
            top_k=top_k,
            threshold=threshold,
            collection_name=collection_name,
            model=model,
            show_sources=show_sources,
            mode=mode,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 RAG Querying Pipeline")
    parser.add_argument(
        "query",
        nargs="*",
        help="Optional question for single-shot mode. Omit to start interactive mode.",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Chunks to retrieve")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_SCORE_THRESHOLD,
        help="Minimum cosine similarity score",
    )
    parser.add_argument("--model", default=DEFAULT_CHAT_MODEL, help="OpenAI chat model")
    parser.add_argument(
        "--mode",
        choices=["hybrid", "dense", "sparse"],
        default="hybrid",
        help="Retrieval mode: 'hybrid' (weighted RRF + LLM), 'dense' (cosine + LLM), or 'sparse' (BM25 chunks only)",
    )
    parser.add_argument(
        "--dense-weight",
        type=float,
        default=DEFAULT_DENSE_WEIGHT,
        help="Weight for dense retrieval in hybrid RRF mode (default: 0.60)",
    )
    parser.add_argument(
        "--sparse-weight",
        type=float,
        default=DEFAULT_SPARSE_WEIGHT,
        help="Weight for sparse BM25 retrieval in hybrid RRF mode (default: 0.40)",
    )
    show_group = parser.add_mutually_exclusive_group()
    show_group.add_argument(
        "--show-chunks",
        "--show-sources",
        dest="show_sources",
        action="store_true",
        default=None,
        help="Print retrieved chunks and scores along with the LLM answer",
    )
    show_group.add_argument(
        "--llm-only",
        dest="show_sources",
        action="store_false",
        help="Print only the LLM answer without retrieved chunks or sources",
    )
    args = parser.parse_args()
    show_sources = SHOW_CHUNKS_WITH_ANSWER if args.show_sources is None else args.show_sources

    load_dotenv(dotenv_path=ENV_PATH)
    if args.mode in {"hybrid", "sparse"}:
        collection_name = os.getenv("QDRANT_HYBRID_COLLECTION_NAME", DEFAULT_HYBRID_COLLECTION_NAME)
    else:
        collection_name = os.getenv("QDRANT_COLLECTION_NAME", DEFAULT_COLLECTION_NAME)

    if args.query:
        query_text = " ".join(args.query).strip()
        answer_query(
            query_text=query_text,
            top_k=args.top_k,
            threshold=args.threshold,
            collection_name=collection_name,
            model=args.model,
            show_sources=show_sources,
            mode=args.mode,
            dense_weight=args.dense_weight,
            sparse_weight=args.sparse_weight,
        )
    else:
        run_interactive_loop(
            top_k=args.top_k,
            threshold=args.threshold,
            collection_name=collection_name,
            model=args.model,
            show_sources=show_sources,
            mode=args.mode,
            dense_weight=args.dense_weight,
            sparse_weight=args.sparse_weight,
        )


if __name__ == "__main__":
    main()
