"""
Handles loading documents (PDF, DOCX, TXT) and splitting them into
overlapping text chunks ready for embedding.
"""
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


@dataclass
class Chunk:
    text: str
    source: str
    page: int
    chunk_id: str


class UnsupportedFileType(ValueError):
    pass


def load_pdf_pages(file_path: str) -> list[dict]:
    """Return a list of {page_number, text} for every page in a PDF."""
    from pypdf import PdfReader

    reader = PdfReader(file_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"page_number": i + 1, "text": text})
    return pages


def load_docx_pages(file_path: str) -> list[dict]:
    """
    DOCX has no native page concept, so the whole document is treated as
    a single logical "page" (page_number=1) for citation purposes.
    """
    import docx  # python-docx

    doc = docx.Document(file_path)
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    if not text.strip():
        return []
    return [{"page_number": 1, "text": text}]


def load_txt_pages(file_path: str) -> list[dict]:
    text = Path(file_path).read_text(encoding="utf-8", errors="ignore")
    if not text.strip():
        return []
    return [{"page_number": 1, "text": text}]


def load_pages(file_path: str) -> list[dict]:
    """Dispatch to the correct loader based on file extension."""
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return load_pdf_pages(file_path)
    if ext == ".docx":
        return load_docx_pages(file_path)
    if ext == ".txt":
        return load_txt_pages(file_path)
    raise UnsupportedFileType(
        f"'{ext}' is not supported. Supported types: {sorted(SUPPORTED_EXTENSIONS)}"
    )


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Splits text into overlapping chunks by word count.
    chunk_size and overlap are measured in words (simple + dependency-free;
    swap for a tokenizer-aware splitter later if you want to be precise).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        if end >= len(words):
            break
        start = end - overlap  # step back to create overlap
    return chunks


def process_file(file_path: str, source_name: str, chunk_size: int = 500,
                  overlap: int = 50) -> list[Chunk]:
    """Load a document and return a flat list of Chunk objects with metadata."""
    pages = load_pages(file_path)
    all_chunks: list[Chunk] = []

    for page in pages:
        page_chunks = chunk_text(page["text"], chunk_size, overlap)
        for idx, chunk in enumerate(page_chunks):
            all_chunks.append(
                Chunk(
                    text=chunk,
                    source=source_name,
                    page=page["page_number"],
                    chunk_id=f"{source_name}_p{page['page_number']}_c{idx}",
                )
            )
    return all_chunks


# Backwards-compatible alias used by earlier versions of the API/tests.
process_pdf = process_file
