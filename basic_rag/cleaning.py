"""Text cleaning and section-aware chunking for Wikipedia-style biographies."""

from dataclasses import dataclass
import re
import unicodedata

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MIN_CHUNK_CHARS = 40

# Inline Wikipedia citations like [1], [23], [e], [page needed], and pronunciation marker ⓘ
_CITATION_RE = re.compile(r"\[\d+\]|\[[a-z]\]|\[page needed\]")
_PRONUNCIATION_ICON_RE = re.compile(r"\s*ⓘ\s*")

# Standalone Wikipedia boilerplate lines to drop
_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:Main articles?:.*|See also:.*|This section is an excerpt from .*|"
    r"Duration: \d+ minute.*|External videos|video icon .*)$"
)


@dataclass(frozen=True)
class TextChunk:
    """Cleaned text chunk with provenance metadata."""

    person: str
    source_file: str
    section: str
    chunk_index: int
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text)


def clean_text(raw: str) -> str:
    """Normalize Unicode, strip Wikipedia citations/boilerplate, and tidy whitespace."""
    text = unicodedata.normalize("NFC", raw).replace("\r\n", "\n").replace("\r", "\n")
    text = _CITATION_RE.sub("", text)
    text = _PRONUNCIATION_ICON_RE.sub(" ", text)

    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if _BOILERPLATE_LINE_RE.match(stripped):
            continue
        cleaned_lines.append(stripped)

    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _is_section_heading(paragraph: str) -> bool:
    """Heuristic for plain-text Wikipedia section headings (short, single-line, no end punctuation)."""
    if "\n" in paragraph or len(paragraph) > 60:
        return False
    if paragraph.endswith((".", "!", "?", ":", ";", ",", ")")):
        return False
    # Exclude short caption/tweet handle fragments starting with '@'
    if paragraph.startswith("@"):
        return False
    return len(paragraph.split()) <= 8


def _split_long_paragraph(paragraph: str, chunk_size: int, overlap: int) -> list[str]:
    """Split a paragraph exceeding chunk_size on sentence or word boundaries with overlap."""
    pieces: list[str] = []
    start = 0
    length = len(paragraph)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            # Prefer breaking at the last sentence boundary, otherwise last space
            split_at = paragraph.rfind(". ", start, end)
            if split_at != -1 and split_at > start + chunk_size // 2:
                end = split_at + 1
            else:
                space_at = paragraph.rfind(" ", start, end)
                if space_at > start + chunk_size // 2:
                    end = space_at

        piece = paragraph[start:end].strip()
        if piece:
            pieces.append(piece)

        if end >= length:
            break
        start = max(end - overlap, start + 1)

    return pieces


def _flush_buffer(
    buffer: list[str],
    section: str,
    person: str,
    source_file: str,
    chunks: list[TextChunk],
) -> None:
    """Emit a TextChunk from buffered paragraphs if it meets the minimum length."""
    if not buffer:
        return
    combined = "\n\n".join(buffer).strip()
    if len(combined) < MIN_CHUNK_CHARS:
        return
    chunks.append(
        TextChunk(
            person=person,
            source_file=source_file,
            section=section,
            chunk_index=len(chunks),
            text=combined,
        )
    )


def chunk_document(
    cleaned_text: str,
    person: str,
    source_file: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Split cleaned document text into section-aware overlapping chunks."""
    paragraphs = [p.strip() for p in cleaned_text.split("\n\n") if p.strip()]
    chunks: list[TextChunk] = []
    current_section = "Introduction"
    buffer: list[str] = []
    buffer_len = 0

    for para in paragraphs:
        if _is_section_heading(para):
            _flush_buffer(buffer, current_section, person, source_file, chunks)
            buffer = []
            buffer_len = 0
            current_section = para
            continue

        if len(para) > chunk_size:
            _flush_buffer(buffer, current_section, person, source_file, chunks)
            buffer = []
            buffer_len = 0
            for piece in _split_long_paragraph(para, chunk_size, chunk_overlap):
                if len(piece) >= MIN_CHUNK_CHARS:
                    chunks.append(
                        TextChunk(
                            person=person,
                            source_file=source_file,
                            section=current_section,
                            chunk_index=len(chunks),
                            text=piece,
                        )
                    )
            continue

        added_len = len(para) + (2 if buffer else 0)
        if buffer and buffer_len + added_len > chunk_size:
            _flush_buffer(buffer, current_section, person, source_file, chunks)
            # Carry trailing overlap from the last chunk within the same section
            prev_text = chunks[-1].text if chunks and chunks[-1].section == current_section else ""
            overlap_seed = prev_text[-chunk_overlap:].lstrip() if chunk_overlap > 0 and prev_text else ""
            # Snap overlap seed to a clean word boundary
            if overlap_seed and " " in overlap_seed:
                overlap_seed = overlap_seed.split(" ", 1)[1]
            buffer = [overlap_seed, para] if overlap_seed else [para]
            buffer_len = sum(len(p) for p in buffer) + (2 if len(buffer) > 1 else 0)
        else:
            buffer.append(para)
            buffer_len += added_len

    _flush_buffer(buffer, current_section, person, source_file, chunks)
    return chunks


# Compact English stopword set for BM25 tokenization (no external corpus download required)
DEFAULT_STOPWORDS: frozenset[str] = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "could", "did", "do", "does",
    "doing", "don't", "down", "during", "each", "few", "for", "from", "further",
    "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself",
    "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of",
    "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out",
    "over", "own", "same", "she", "should", "so", "some", "such", "than", "that",
    "the", "their", "theirs", "them", "themselves", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "would", "you", "your", "yours", "yourself",
    "yourselves",
})


def clean_for_bm25(
    text: str,
    stopwords: frozenset[str] | set[str] = DEFAULT_STOPWORDS,
) -> list[str]:
    """Normalize text, strip punctuation/extra spaces/stopwords, and return BM25 tokens."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    alnum_only = re.sub(r"[^a-z0-9\s]", " ", normalized)
    collapsed = re.sub(r"\s+", " ", alnum_only).strip()
    return [tok for tok in collapsed.split() if len(tok) > 1 and tok not in stopwords]

