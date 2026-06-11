# Beginner RAG Pipeline With Course PDFs

This project builds a local Retrieval-Augmented Generation pipeline over the provided course PDFs in `data/`. The attached files cover database topics such as SQL, LCD/LMD/LID, normalization, relational algebra, constraints, and PL/SQL.

## What This Builds

- `ingest.py` extracts PDF pages, cleans text, chunks with `RecursiveCharacterTextSplitter`, and saves `artifacts/chunks.jsonl`.
- `index.py` embeds chunks with `sentence-transformers/all-MiniLM-L6-v2`, builds FAISS, and saves `artifacts/faiss_index/`.
- `retrieve_generate.py` retrieves top-5 chunks, builds a cited context prompt, and calls Groq `llama-3.1-8b-instant` by default.
- `evaluate.py` runs 8 real course questions and reports keyword coverage plus source hit rate.
- `app.py` launches a small Gradio interface with an answer area and collapsible sources.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create a Groq API key, then set it in PowerShell:

```powershell
$env:GROQ_API_KEY="gsk_your_key_here"
```

You can also create a local `.env` file:

```text
GROQ_API_KEY=gsk_your_key_here
GROQ_MODEL=llama-3.1-8b-instant
```

`GROQ_MODEL` is optional. Keep it only if you want to override the default model without editing Python code.

## Add PDFs

Put course PDFs in the `data/` folder. This project already includes the attached files:

- `data/chapitre-0.pdf` — Langage de Contrôle de Données (LCD)
- `data/chapitre-1.pdf` — Langage d’Interrogation de Données (LID)
- `data/chapitre-2.pdf` — Langage de Manipulation de Données (LMD) and LCT
- `data/Chapitre-3.pdf` — Dépendances et normalisation
- `data/Chapitre-4.pdf` — Algèbre relationnelle
- `data/chapitre-5.pdf` — Langage SQL and constraints
- `data/chapitre-6.pdf` — Programmer avec PL/SQL

## Run In Order

```powershell
python ingest.py
python index.py
python retrieve_generate.py
python evaluate.py
python app.py
```

Open the Gradio URL printed by `python app.py`, usually `http://127.0.0.1:7860`.

## Example Questions From The PDFs

- `À quoi sert HAVING et en quoi est-il différent de WHERE ?`
- `Quels privilèges peut-on accorder avec GRANT ?`
- `Quelles sont les commandes INSERT, UPDATE et DELETE ?`
- `Qu'est-ce qu'une dépendance fonctionnelle X vers Y ?`
- `Quels sont les opérateurs relationnels spécifiques en algèbre relationnelle ?`
- `Qu'est-ce qu'une clé étrangère en SQL ?`
- `Quelles sont les étapes d'utilisation d'un curseur explicite ?`
- `Quelles sont les trois sections possibles d'un bloc PL/SQL ?`

## Notes For Students

- RAG first retrieves relevant chunks from FAISS, then gives only those chunks to the LLM.
- Citations like `[Source: chapitre-6.pdf, page 4]` come from chunk metadata created during ingestion.
- If an answer is not in the retrieved context, the prompt tells the model to say it does not know.
- Re-run `python ingest.py` and `python index.py` whenever you add, remove, or edit PDFs in `data/`.
# RAG
