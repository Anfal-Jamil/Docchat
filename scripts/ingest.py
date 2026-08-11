"""
Headless ingestion helper — useful for seeding the vector store before
running eval, or for batch-ingesting a folder of documents.

Usage:
    python -m scripts.ingest path/to/file.pdf
    python -m scripts.ingest path/to/folder/
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion import process_file, SUPPORTED_EXTENSIONS  # noqa: E402
from app.vector_store import VectorStore  # noqa: E402


def ingest_path(path: Path, store: VectorStore) -> None:
    if path.is_dir():
        files = [p for p in path.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS]
        if not files:
            print(f"No supported files found in {path}")
            return
        for f in files:
            ingest_path(f, store)
        return

    print(f"Ingesting {path.name}...")
    chunks = process_file(str(path), source_name=path.name)
    if not chunks:
        print(f"  Warning: no extractable text found in {path.name}, skipped.")
        return
    added = store.add_chunks(chunks)
    print(f"  Added {added} chunks.")


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into DocChat's vector store")
    parser.add_argument("path", help="Path to a file or folder of files")
    args = parser.parse_args()

    path = Path(args.path)
    if not path.exists():
        print(f"Path does not exist: {path}")
        sys.exit(1)

    store = VectorStore()
    ingest_path(path, store)
    print("Done.")


if __name__ == "__main__":
    main()
