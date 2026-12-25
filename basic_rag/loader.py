"""Document loader for the basic_rag knowledge base."""

from dataclasses import dataclass
from pathlib import Path

PERSON_MAP: dict[str, str] = {
    "altman.txt": "Sam Altman",
    "musk.txt": "Elon Musk",
    "dario.txt": "Dario Amodei",
}

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class RawDocument:
    """Represents a loaded text document before cleaning and chunking."""

    person: str
    source_file: str
    content: str


def load_documents(data_dir: Path = DEFAULT_DATA_DIR) -> list[RawDocument]:
    """Load all .txt files from data_dir and map them to canonical person names."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    documents: list[RawDocument] = []
    for file_path in sorted(data_dir.glob("*.txt")):
        person = PERSON_MAP.get(file_path.name, file_path.stem.replace("_", " ").title())
        content = file_path.read_text(encoding="utf-8")
        documents.append(
            RawDocument(
                person=person,
                source_file=file_path.name,
                content=content,
            )
        )

    if not documents:
        raise ValueError(f"No .txt files found in {data_dir}")

    return documents
