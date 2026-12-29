"""Prompt assembly and grounded OpenAI chat completion for Phase 2."""

import os
from openai import OpenAI

from retriever import RetrievedChunk

DEFAULT_CHAT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about Sam Altman, Elon Musk, and Dario Amodei. "
    "Answer ONLY using the provided context excerpts. Do NOT use outside knowledge. "
    "If the provided context does not contain enough information to answer the question, "
    'reply: "I don\'t have enough information in the provided knowledge base to answer that." '
    "Always cite your sources inline using the format [Person — Section, chunk N] for claims you make."
)


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks and their metadata into a prompt context block."""
    sections: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        header = (
            f"[Source {idx} | {chunk.person} — {chunk.section}, "
            f"chunk {chunk.chunk_index} | score: {chunk.score:.4f}]"
        )
        sections.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(sections)


def format_sources_footer(chunks: list[RetrievedChunk]) -> str:
    """Build a compact list of cited sources for display below the answer."""
    lines = ["Sources:"]
    for chunk in chunks:
        lines.append(
            f"  - {chunk.person} — {chunk.section} "
            f"({chunk.source_file}, chunk {chunk.chunk_index}, score: {chunk.score:.4f})"
        )
    return "\n".join(lines)


def generate_answer(
    query_text: str,
    chunks: list[RetrievedChunk],
    model: str = DEFAULT_CHAT_MODEL,
    api_key: str | None = None,
    include_sources: bool = True,
) -> str:
    """Generate a strictly grounded answer from retrieved chunks via OpenAI Chat Completions."""
    if not chunks:
        return "No relevant information found in the knowledge base."

    resolved_key = api_key or os.getenv("OPENAI_API_KEY")
    if not resolved_key:
        raise ValueError("Missing OPENAI_API_KEY in environment or basic_rag/.env")

    context_block = format_context(chunks)
    user_message = (
        f"Context:\n{context_block}\n\n"
        f"Question: {query_text}\n\n"
        "Answer (using only the context above, with inline citations):"
    )

    client = OpenAI(api_key=resolved_key)
    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )
    answer = (response.choices[0].message.content or "").strip()
    if include_sources:
        return f"{answer}\n\n{format_sources_footer(chunks)}"
    return answer
