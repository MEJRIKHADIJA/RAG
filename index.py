"""Embed ingested chunks, build a local FAISS vector index, and validate search."""

import json
import sys
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


ARTIFACTS_DIR = Path("artifacts")
CHUNKS_PATH = ARTIFACTS_DIR / "chunks.jsonl"
INDEX_DIR = ARTIFACTS_DIR / "faiss_index"


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


VALIDATION_QUERIES = [
    "À quoi sert la clause HAVING par rapport à WHERE ?",
    "Quels privilèges peut-on accorder avec GRANT ?",
    "Quelles sont les étapes d'utilisation d'un curseur explicite ?",
]


def load_chunks(chunks_path: Path = CHUNKS_PATH) -> list[Document]:
    """Load JSONL chunks produced by ingest.py.

    Parameters:
        chunks_path: Path to the saved chunk JSONL file.

    Returns:
        A list of LangChain Document objects ready for embedding.
    """
    if not chunks_path.exists():
        raise FileNotFoundError("Run `python ingest.py` before building the index.")
    documents: list[Document] = []
    with chunks_path.open("r", encoding="utf-8") as file:
        for line in file:
            # Each line is one chunk with text plus source/page metadata.
            row = json.loads(line)
            documents.append(Document(**row))
    return documents


def build_embeddings() -> HuggingFaceEmbeddings:
    """Create the free HuggingFace embedding model.

    Parameters:
        None.

    Returns:
        A LangChain embedding object backed by all-MiniLM-L6-v2.
    """

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_faiss_index(documents: list[Document], embeddings: HuggingFaceEmbeddings) -> FAISS:
    """Create a FAISS vector store from embedded documents.

    Parameters:
        documents: Chunk documents to embed and store.
        embeddings: Embedding model used to convert text into vectors.

    Returns:
        A FAISS vector store that can perform semantic similarity search.
    """
    if not documents:
        raise ValueError("Cannot build a FAISS index from an empty document list.")
    print(f"📄 Embedding {len(documents)} chunks with {EMBEDDING_MODEL_NAME}")
    # FAISS stores vectors locally, while LangChain keeps metadata beside them.
    return FAISS.from_documents(documents, embeddings)


def save_index(vectorstore: FAISS, index_dir: Path = INDEX_DIR) -> None:
    """Save the FAISS index and metadata to disk.

    Parameters:
        vectorstore: FAISS vector store created from the course chunks.
        index_dir: Folder where FAISS files should be written.

    Returns:
        None. The function writes local index files for later retrieval.
    """
    index_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_dir))
    print(f" Saved FAISS index to {index_dir}")


def print_search_result(query: str, rank: int, document: Document) -> None:
    """Print one retrieved chunk in a compact validation format.

    Parameters:
        query: User-style question used for similarity search.
        rank: 1-based result rank returned by FAISS.
        document: Retrieved chunk document.

    Returns:
        None. The function only prints a readable search result.
    """
    source = document.metadata["source"]
    page = document.metadata["page"]
    chunk_id = document.metadata["chunk_id"]
    snippet = document.page_content[:180].replace("\n", " ")
    print(f"  {rank}. {source} page {page} ({chunk_id}) → {snippet}...")


def validate_index(vectorstore: FAISS, queries: list[str] = VALIDATION_QUERIES) -> None:
    """Run sample similarity searches to confirm the index is useful.

    Parameters:
        vectorstore: Loaded or newly built FAISS vector store.
        queries: Natural-language questions used as validation probes.

    Returns:
        None. The function prints the top retrieved chunks for each query.
    """
    print("Running 3 validation similarity queries")
    for query in queries:
        print(f"\n Query: {query}")
        results = vectorstore.similarity_search(query, k=3)
        for rank, document in enumerate(results, start=1):
            print_search_result(query, rank, document)


def main() -> None:
    """Build and validate the local FAISS index.

    Parameters:
        None.

    Returns:
        None. The function writes the index and prints validation output.
    """
    documents = load_chunks()
    embeddings = build_embeddings()
    vectorstore = build_faiss_index(documents, embeddings)
    save_index(vectorstore)
    validate_index(vectorstore)


if __name__ == "__main__":
    
    main()
