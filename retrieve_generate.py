"""Retrieve relevant course chunks from FAISS and answer with Groq Llama 3."""

# ── Standard Library Imports ──
import os
import re
import sys
from pathlib import Path
from typing import Any

# ── Third-Party Imports ──
from dotenv import load_dotenv
from groq import Groq
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# ── Project Settings ──
INDEX_DIR = Path("artifacts") / "faiss_index"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL_NAME = "llama-3.1-8b-instant"
DEFAULT_TOP_K = 5

# Configure stdout so emoji progress messages work on Windows terminals.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_environment() -> None:
    """Load environment variables from a local .env file if present.

    Parameters:
        None.

    Returns:
        None. The function updates os.environ through python-dotenv.
    """
    # .env keeps secrets out of code while staying beginner-friendly locally.
    load_dotenv()


def build_embeddings() -> HuggingFaceEmbeddings:
    """Create the same embedding model used during indexing.

    Parameters:
        None.

    Returns:
        A HuggingFace embedding object compatible with the saved FAISS index.
    """
    # The retrieval embedding model must match the indexing embedding model.
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_vectorstore(index_dir: Path = INDEX_DIR) -> FAISS:
    """Load the local FAISS vector store from disk.

    Parameters:
        index_dir: Folder created by index.py.

    Returns:
        A FAISS vector store ready for similarity search.
    """
    if not index_dir.exists():
        raise FileNotFoundError("Run `python index.py` before asking questions.")
    embeddings = build_embeddings()
    # LangChain stores metadata in a pickle file; only load indexes you created.
    return FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def normalize_question_for_retrieval(question: str) -> str:
    """Normalize common course-query variants before semantic search.

    Parameters:
        question: Raw user question.

    Returns:
        A retrieval-friendly version of the question.
    """
    normalized = question.strip().replace("’", "'")
    normalized = re.sub(r"\bpl\s*/?\s*sql\b", "PL/SQL", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bd\s*'?\s*un\b", "d'un", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bblocks?\b", "bloc", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bparties?\b", "sections", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def build_retrieval_queries(question: str) -> list[str]:
    """Create search queries that tolerate small spelling/formulation changes.

    Parameters:
        question: Raw user question.

    Returns:
        Ordered list of unique queries to run against FAISS.
    """
    original = question.strip()
    normalized = normalize_question_for_retrieval(original)
    candidates = [normalized, original]
    queries = []
    for candidate in candidates:
        if candidate and candidate not in queries:
            queries.append(candidate)
    return queries


def document_key(document: Document) -> tuple[Any, Any, Any]:
    """Build a stable key used to deduplicate retrieved chunks.

    Parameters:
        document: Retrieved chunk document.

    Returns:
        A tuple identifying one chunk.
    """
    return (
        document.metadata.get("source"),
        document.metadata.get("page"),
        document.metadata.get("chunk_id"),
    )


def retrieve_context(vectorstore: FAISS, question: str, top_k: int = DEFAULT_TOP_K) -> list[Document]:
    """Retrieve the most relevant chunks for a question.

    Parameters:
        vectorstore: FAISS index loaded from disk.
        question: User question to search semantically.
        top_k: Number of chunks to retrieve.

    Returns:
        A ranked list of relevant chunk documents.
    """
    documents = []
    seen_keys = set()
    for query in build_retrieval_queries(question):
        for document in vectorstore.similarity_search(query, k=top_k):
            key = document_key(document)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            documents.append(document)
            if len(documents) >= top_k:
                return documents
    return documents


def format_context_block(rank: int, document: Document) -> str:
    """Format one retrieved chunk with a citation header.

    Parameters:
        rank: 1-based rank of the retrieved chunk.
        document: Chunk document containing text and metadata.

    Returns:
        A numbered context block for the LLM prompt.
    """
    source = document.metadata["source"]
    page = document.metadata["page"]
    text = document.page_content
    return f"[{rank}] Source: {source}, page {page}\n{text}"


def format_context(documents: list[Document]) -> str:
    """Turn retrieved documents into numbered context blocks.

    Parameters:
        documents: Retrieved chunk documents.

    Returns:
        A single context string that can be inserted into the LLM prompt.
    """
    blocks = [format_context_block(rank, doc) for rank, doc in enumerate(documents, start=1)]
    return "\n\n".join(blocks)


def build_prompt(question: str, context: str) -> str:
    """Build a grounded prompt that forbids unsupported answers.

    Parameters:
        question: User question.
        context: Numbered source blocks retrieved from FAISS.

    Returns:
        A prompt string for the Groq chat completion API.
    """
    return f"""Tu es un assistant pédagogique spécialisé dans le cours fourni.

Règles obligatoires:
1. Réponds UNIQUEMENT avec les informations présentes dans le CONTEXTE.
2. Si le contexte ne contient pas la réponse, dis: "Je ne sais pas d'après les documents fournis."
3. Cite tes sources avec le format exact [Source: filename, page X].
4. Réponds clairement, en français, comme à un étudiant débutant.
5. Lis tous les blocs du CONTEXTE avant de conclure que la réponse est absente.

CONTEXTE:
{context}

QUESTION:
{question}

RÉPONSE CITÉE:"""


def build_groq_client() -> Groq:
    """Create a Groq client using GROQ_API_KEY from the environment.

    Parameters:
        None.

    Returns:
        An authenticated Groq API client.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Set GROQ_API_KEY before calling the Groq API.")
    return Groq(api_key=api_key)


def get_groq_model_name() -> str:
    """Read the Groq model name from the environment or use a safe default.

    Parameters:
        None.

    Returns:
        A Groq model ID used for chat completions.
    """
    # An environment override avoids code changes when Groq retires a model.
    return os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL_NAME)


def call_groq(prompt: str) -> str:
    """Call Groq Llama 3 with a low-temperature grounded prompt.

    Parameters:
        prompt: Fully formatted prompt containing context and question.

    Returns:
        The model answer as plain text.
    """
    client = build_groq_client()
    response = client.chat.completions.create(
        model=get_groq_model_name(),
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    # The first choice contains the assistant message returned by Groq.
    return response.choices[0].message.content.strip()


def format_sources(documents: list[Document]) -> list[dict[str, Any]]:
    """Convert retrieved documents into UI- and eval-friendly source records.

    Parameters:
        documents: Retrieved chunk documents.

    Returns:
        A list of dictionaries containing citation metadata and chunk text.
    """
    sources = []
    for rank, document in enumerate(documents, start=1):
        sources.append(
            {
                "rank": rank,
                "source": document.metadata["source"],
                "page": document.metadata["page"],
                "chunk_id": document.metadata["chunk_id"],
                "text": document.page_content,
            }
        )
    return sources


def answer_question(question: str, top_k: int = DEFAULT_TOP_K) -> dict[str, Any]:
    """Run retrieve-then-generate for one user question.

    Parameters:
        question: Natural-language question about the course PDFs.
        top_k: Number of retrieved chunks to place in the prompt.

    Returns:
        A dictionary with the generated answer and retrieved sources.
    """
    load_environment()
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("Set GROQ_API_KEY before calling the Groq API.")
    vectorstore = load_vectorstore()
    documents = retrieve_context(vectorstore, question, top_k=top_k)
    context = format_context(documents)
    prompt = build_prompt(question, context)
    answer = call_groq(prompt)
    return {"answer": answer, "sources": format_sources(documents)}


def print_rag_result(result: dict[str, Any]) -> None:
    """Print a RAG answer and its retrieved sources.

    Parameters:
        result: Dictionary returned by answer_question.

    Returns:
        None. The function prints a readable terminal response.
    """
    print("\n✅ Answer\n")
    print(result["answer"])
    print("\n📄 Sources")
    for source in result["sources"]:
        print(f"- {source['source']} page {source['page']} ({source['chunk_id']})")


def main() -> None:
    """Run a terminal demo question against the RAG pipeline.

    Parameters:
        None.

    Returns:
        None. The function prints the answer and source list.
    """
    question = "Quelles sont les sections d'un bloc PL/SQL ?"
    print(f"📄 Demo question: {question}")
    try:
        result = answer_question(question)
        print_rag_result(result)
    except ValueError as exc:
        print(f"⚠️ {exc}")
        print("⚠️ Set GROQ_API_KEY, then rerun `python retrieve_generate.py`.")


if __name__ == "__main__":
    # Running as a script asks one real course question using the Groq API.
    main()
