"""Evaluate retrieval and grounded answer quality on real course questions."""

# ── Standard Library Imports ──
import os
import sys
import unicodedata
from dataclasses import dataclass
from typing import Any

# ── Local Imports ──
from retrieve_generate import (
    DEFAULT_TOP_K,
    format_sources,
    load_environment,
    load_vectorstore,
    retrieve_context,
    answer_question,
)

# Configure stdout so emoji progress messages work on Windows terminals.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


@dataclass(frozen=True)
class EvalCase:
    """Describe one evaluation question and its expected evidence.

    Attributes:
        question: Course-based question to ask the RAG system.
        expected_keywords: Phrases that should appear in the answer or context.
        expected_sources: PDF filenames that should be retrieved.
    """

    question: str
    expected_keywords: list[str]
    expected_sources: list[str]


# ── Evaluation Set From The Provided PDFs ──
EVAL_SET = [
    EvalCase(
        question="Quelles sont les deux catégories de privilèges dans le LCD Oracle ?",
        expected_keywords=["privilège système", "privilège objet", "ordre SQL", "objet"],
        expected_sources=["chapitre-0.pdf"],
    ),
    EvalCase(
        question="À quoi sert la clause HAVING par rapport à WHERE ?",
        expected_keywords=["GROUP BY", "groupes", "WHERE", "lignes", "condition"],
        expected_sources=["chapitre-1.pdf"],
    ),
    EvalCase(
        question="Quelles sont les trois commandes du langage de manipulation de données ?",
        expected_keywords=["INSERT", "UPDATE", "DELETE"],
        expected_sources=["chapitre-2.pdf"],
    ),
    EvalCase(
        question="Que fait la commande ROLLBACK dans une transaction Oracle ?",
        expected_keywords=["annuler", "modifications", "dernier point de validation", "transaction"],
        expected_sources=["chapitre-2.pdf"],
    ),
    EvalCase(
        question="Qu'est-ce qu'une dépendance fonctionnelle X vers Y ?",
        expected_keywords=["chaque valeur", "détermine", "une seule valeur", "Y"],
        expected_sources=["Chapitre-3.pdf"],
    ),
    EvalCase(
        question="Quels sont les opérateurs relationnels spécifiques en algèbre relationnelle ?",
        expected_keywords=["Sélection", "Projection", "Jointure", "Division", "Renommage"],
        expected_sources=["Chapitre-4.pdf"],
    ),
    EvalCase(
        question="Qu'est-ce qu'une clé étrangère en SQL ?",
        expected_keywords=["relier deux tables", "clé primaire", "référencement", "colonne"],
        expected_sources=["chapitre-5.pdf"],
    ),
    EvalCase(
        question="Quelles sont les trois sections possibles d'un bloc PL/SQL ?",
        expected_keywords=["déclaration", "exécution", "gestion des erreurs", "facultative", "obligatoire"],
        expected_sources=["chapitre-6.pdf"],
    ),
]


def normalize_text(text: str) -> str:
    """Normalize text for forgiving keyword matching.

    Parameters:
        text: Any answer, context, source, or keyword text.

    Returns:
        Lowercase ASCII-like text with accents removed.
    """
    # Removing accents makes French keyword matching less brittle.
    decomposed = unicodedata.normalize("NFD", text)
    without_accents = "".join(char for char in decomposed if unicodedata.category(char) != "Mn")
    return without_accents.lower()


def keyword_coverage(text: str, keywords: list[str]) -> float:
    """Compute the fraction of expected keywords found in text.

    Parameters:
        text: Answer or retrieved context to inspect.
        keywords: Expected phrases for one evaluation question.

    Returns:
        A score between 0.0 and 1.0.
    """
    normalized_text = normalize_text(text)
    matches = [keyword for keyword in keywords if normalize_text(keyword) in normalized_text]
    return len(matches) / len(keywords)


def source_hit(sources: list[dict[str, Any]], expected_sources: list[str]) -> bool:
    """Check whether retrieval returned at least one expected source file.

    Parameters:
        sources: Retrieved source dictionaries from the RAG pipeline.
        expected_sources: Filenames that should support the answer.

    Returns:
        True when any retrieved source filename is expected.
    """
    retrieved = {source["source"] for source in sources}
    return any(expected_source in retrieved for expected_source in expected_sources)


def context_text(sources: list[dict[str, Any]]) -> str:
    """Join retrieved chunks into one text block for fallback evaluation.

    Parameters:
        sources: Retrieved source dictionaries from the RAG pipeline.

    Returns:
        Concatenated retrieved chunk text.
    """
    return "\n".join(source["text"] for source in sources)


def evaluate_case(eval_case: EvalCase, use_llm: bool, vectorstore: Any | None = None) -> dict[str, Any]:
    """Evaluate one case using either full RAG or retrieval-only fallback.

    Parameters:
        eval_case: Question plus expected keywords and sources.
        use_llm: Whether to call Groq for generated answers.
        vectorstore: Optional preloaded FAISS store for retrieval-only evaluation.

    Returns:
        A dictionary of scores and source information for summary printing.
    """
    if use_llm:
        result = answer_question(eval_case.question, top_k=DEFAULT_TOP_K)
        answer_text = result["answer"]
        sources = result["sources"]
    else:
        if vectorstore is None:
            raise ValueError("A vectorstore is required for retrieval-only evaluation.")
        documents = retrieve_context(vectorstore, eval_case.question)
        sources = format_sources(documents)
        answer_text = context_text(sources)
    return {
        "question": eval_case.question,
        "keyword_score": keyword_coverage(answer_text, eval_case.expected_keywords),
        "source_hit": source_hit(sources, eval_case.expected_sources),
        "top_source": sources[0]["source"] if sources else "none",
    }


def print_summary(rows: list[dict[str, Any]]) -> None:
    """Print a compact evaluation table and aggregate metrics.

    Parameters:
        rows: Per-question evaluation results.

    Returns:
        None. The function prints scores to the terminal.
    """
    print("\n✅ Evaluation Summary")
    print("| # | Keyword Coverage | Source Hit | Top Source | Question |")
    print("|---|------------------|------------|------------|----------|")
    for index, row in enumerate(rows, start=1):
        hit_icon = "✅" if row["source_hit"] else "⚠️"
        print(f"| {index} | {row['keyword_score']:.2f} | {hit_icon} | {row['top_source']} | {row['question']} |")
    mean_keywords = sum(row["keyword_score"] for row in rows) / len(rows)
    mean_sources = sum(1 for row in rows if row["source_hit"]) / len(rows)
    print(f"\n✅ Mean keyword coverage: {mean_keywords:.2f}")
    print(f"✅ Source hit rate: {mean_sources:.2f}")


def run_evaluation() -> list[dict[str, Any]]:
    """Run the complete evaluation set.

    Parameters:
        None.

    Returns:
        A list of result dictionaries, one per evaluation question.
    """
    load_environment()
    use_llm = bool(os.getenv("GROQ_API_KEY"))
    if not use_llm:
        print("⚠️ GROQ_API_KEY is missing; evaluating retrieved context instead of LLM answers.")
    vectorstore = None if use_llm else load_vectorstore()
    rows = [evaluate_case(eval_case, use_llm, vectorstore) for eval_case in EVAL_SET]
    print_summary(rows)
    return rows


if __name__ == "__main__":
    # Running as a script evaluates 8 real questions from the course PDFs.
    run_evaluation()
