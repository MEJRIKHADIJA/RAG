"""Load course PDFs, clean their text, split them into chunks, and save JSONL.

Run this file first because the FAISS indexer needs the chunk file produced here.
"""


import json
import re
import sys
from pathlib import Path


from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


DATA_DIR = Path("data")
ARTIFACTS_DIR = Path("artifacts")
CHUNKS_PATH = ARTIFACTS_DIR / "chunks.jsonl"


CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def find_pdf_files(data_dir: Path) -> list[Path]:
    """Return all PDF files found in the data folder.

    Parameters:
        data_dir: Folder that contains the course PDF files.

    Returns:
        A sorted list of PDF paths so runs are deterministic and easy to debug.
    """
    # Sorting keeps chunk IDs stable when the same PDFs are ingested again.
    return sorted(data_dir.glob("*.pdf"))


def clean_text(raw_text: str) -> str:
    """Normalize extracted PDF text before chunking.

    Parameters:
        raw_text: Text extracted from one PDF page.

    Returns:
        Cleaned text with compact spaces and consistent punctuation spacing.
    """
    # Replace null bytes because some slide PDFs contain invisible control chars.
    text = raw_text.replace("\x00", " ")
    # Collapse all whitespace so chunks are easier for embeddings to compare.
    text = re.sub(r"\s+", " ", text)
    # Remove spaces before punctuation to make citations and snippets readable.
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    # Trim the ends because empty padding adds noise to embeddings.
    return text.strip()


def load_pdf_pages(pdf_path: Path) -> list[Document]:
    """Extract one LangChain document per non-empty PDF page.

    Parameters:
        pdf_path: Path to a single PDF file.

    Returns:
        Page-level documents with source filename and 1-based page metadata.
    """
    reader = PdfReader(str(pdf_path))
    documents: list[Document] = []
    for page_index, page in enumerate(reader.pages, start=1):
        # PDF extraction can return None when a page has no selectable text.
        text = clean_text(page.extract_text() or "")
        if text:
            # Metadata travels with chunks so answers can cite their source.
            metadata = {"source": pdf_path.name, "page": page_index}
            documents.append(Document(page_content=text, metadata=metadata))
    return documents


def build_text_splitter() -> RecursiveCharacterTextSplitter:
    """Create the recursive splitter used by the RAG pipeline.

    Parameters:
        None.

    Returns:
        A RecursiveCharacterTextSplitter configured for medium-size study chunks.
    """
    # Recursive splitting preserves paragraphs/sentences when possible.
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )


def chunk_pages(page_documents: list[Document]) -> list[Document]:
    """Split page documents into retrieval-ready chunks.

    Parameters:
        page_documents: Documents where each item represents one PDF page.

    Returns:
        Smaller documents with source, page, and unique chunk_id metadata.
    """
    splitter = build_text_splitter()
    chunks = splitter.split_documents(page_documents)
    for chunk_index, chunk in enumerate(chunks, start=1):
        # chunk_id lets us trace an answer back to the exact stored chunk.
        chunk.metadata["chunk_id"] = f"chunk-{chunk_index:05d}"
    return chunks


def save_chunks(chunks: list[Document], output_path: Path) -> None:
    """Write chunks to JSONL so indexing can run as a separate step.

    Parameters:
        chunks: Retrieval chunks produced by the splitter.
        output_path: Destination JSONL file path.

    Returns:
        None. The function writes one JSON object per line to disk.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            # JSONL is simple, inspectable, and works well for local pipelines.
            row = {"page_content": chunk.page_content, "metadata": chunk.metadata}
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def ingest_pdfs(data_dir: Path = DATA_DIR, chunks_path: Path = CHUNKS_PATH) -> list[Document]:
    """Run the full ingestion stage from PDFs to saved chunks.

    Parameters:
        data_dir: Folder containing PDF files to ingest.
        chunks_path: JSONL path where chunks should be saved.

    Returns:
        The in-memory list of chunk documents for optional inspection.
    """
    pdf_files = find_pdf_files(data_dir)
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in {data_dir.resolve()}")
    print(f"Found {len(pdf_files)} PDF files in {data_dir}/")
    page_documents = []
    for pdf_path in pdf_files:
        print(f" Reading {pdf_path.name}")
        page_documents.extend(load_pdf_pages(pdf_path))
    chunks = chunk_pages(page_documents)
    save_chunks(chunks, chunks_path)
    print(f" Saved {len(chunks)} chunks to {chunks_path}")
    return chunks


def preview_chunks(chunks: list[Document], limit: int = 3) -> None:
    """Print a tiny preview so beginners can verify ingestion worked.

    Parameters:
        chunks: Chunk documents produced by ingestion.
        limit: Maximum number of chunks to print.

    Returns:
        None. The function only prints a readable preview.
    """
    for chunk in chunks[:limit]:
        source = chunk.metadata["source"]
        page = chunk.metadata["page"]
        chunk_id = chunk.metadata["chunk_id"]
        print(f" {chunk_id} | {source} page {page}: {chunk.page_content[:140]}...")


if __name__ == "__main__":
   
    created_chunks = ingest_pdfs()
    preview_chunks(created_chunks)
