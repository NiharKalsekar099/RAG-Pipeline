"""Phase 2 Querying Pipeline: interactive and single-shot RAG Q&A over Qdrant + OpenAI."""

import argparse
import os
from pathlib import Path
from dotenv import load_dotenv

from llm import DEFAULT_CHAT_MODEL, generate_answer
from retriever import (
    DEFAULT_SCORE_THRESHOLD,
    DEFAULT_TOP_K,
    RetrievedChunk,
    retrieve_relevant_chunks,
)
from vector_store import DEFAULT_COLLECTION_NAME

ENV_PATH = Path(__file__).resolve().parent / ".env"


def print_retrieved_sources(chunks: list[RetrievedChunk]) -> None:
    """Print retrieved chunk metadata and text previews for debugging."""
    print(f"\n[Retrieved {len(chunks)} chunks]")
    print("-" * 50)
    for idx, chunk in enumerate(chunks, start=1):
        preview = chunk.text[:200].replace("\n", " ")
        if len(chunk.text) > 200:
            preview += "..."
        print(
            f"{idx}. {chunk.person} — {chunk.section} "
            f"(chunk {chunk.chunk_index}, score: {chunk.score:.4f})\n   {preview}\n"
        )


def answer_query(
    query_text: str,
    top_k: int,
    threshold: float,
    collection_name: str,
    model: str,
    show_sources: bool,
) -> None:
    """Retrieve matching chunks and print the grounded LLM response."""
    chunks = retrieve_relevant_chunks(
        query_text=query_text,
        top_k=top_k,
        score_threshold=threshold,
        collection_name=collection_name,
    )
    if show_sources:
        print_retrieved_sources(chunks)

    result = generate_answer(query_text=query_text, chunks=chunks, model=model)
    print(f"\n{result}\n")


def run_interactive_loop(
    top_k: int,
    threshold: float,
    collection_name: str,
    model: str,
    show_sources: bool,
) -> None:
    """Run an interactive Q&A loop until the user types 'exit' or 'quit'."""
    print(f"Interactive RAG Q&A (collection='{collection_name}', model='{model}')")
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
        "--show-sources",
        action="store_true",
        help="Print retrieved chunk previews and scores before the answer",
    )
    args = parser.parse_args()

    load_dotenv(dotenv_path=ENV_PATH)
    collection_name = os.getenv("QDRANT_COLLECTION_NAME", DEFAULT_COLLECTION_NAME)

    if args.query:
        query_text = " ".join(args.query).strip()
        answer_query(
            query_text=query_text,
            top_k=args.top_k,
            threshold=args.threshold,
            collection_name=collection_name,
            model=args.model,
            show_sources=args.show_sources,
        )
    else:
        run_interactive_loop(
            top_k=args.top_k,
            threshold=args.threshold,
            collection_name=collection_name,
            model=args.model,
            show_sources=args.show_sources,
        )


if __name__ == "__main__":
    main()
