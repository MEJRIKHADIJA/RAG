

import traceback

import gradio as gr
from dotenv import load_dotenv


load_dotenv()


from retrieve_generate import answer_question


EXAMPLE_QUESTIONS = [
    "Quelles sont les trois sections possibles d'un bloc PL/SQL ?",
    "Quels sont les opérateurs relationnels spécifiques en algèbre relationnelle ?",
    "À quoi sert HAVING et en quoi est-il différent de WHERE ?",
]


def format_sources_markdown(sources: list[dict]) -> str:
    """Format retrieved chunks for the collapsible Sources panel.

    Parameters:
        sources: Source dictionaries returned by answer_question.

    Returns:
        Markdown text listing each source citation and chunk preview.
    """
    if not sources:
        return " Aucun chunk récupéré."
    blocks = []
    for source in sources:
        citation = f"**{source['rank']}. {source['source']} — page {source['page']} ({source['chunk_id']})**"
        # Show only a preview of the chunk text to keep the UI readable
        preview = source["text"][:300] + ("..." if len(source["text"]) > 300 else "")
        blocks.append(f"{citation}\n\n{preview}")
    return "\n\n---\n\n".join(blocks)


def respond(question: str) -> tuple[str, str]:
    """Answer one UI question and return answer plus sources.

    Parameters:
        question: User question typed in the Gradio textbox.

    Returns:
        A tuple containing answer markdown and sources markdown.
    """
    if not question.strip():
        return " Pose une question sur le cours.", ""
    try:
        result = answer_question(question)
        # Return the answer text and formatted sources separately
        return result["answer"], format_sources_markdown(result["sources"])
    except Exception as exc:
        # Affiche l'erreur complète pour faciliter le débogage
        full_trace = traceback.format_exc()
        return (
            f"Erreur: {exc}\n\n{full_trace}",
            "Vérifie que `ingest.py`, `index.py` ont bien été exécutés et que `GROQ_API_KEY` est défini dans `.env`.",
        )


def build_app() -> gr.Blocks:
    """Create the Gradio Blocks interface.

    Parameters:
        None.

    Returns:
        A configured Gradio Blocks app ready to launch.
    """
    with gr.Blocks(title="RAG Assistant — Cours SQL", theme=gr.themes.Soft()) as demo:

   
        gr.Markdown("#  RAG Assistant — Cours SQL")
        gr.Markdown(
            "Pose une question sur le cours. "
            "Le modèle répond **uniquement** avec les chunks récupérés et cite les pages."
        )
        with gr.Row():
            with gr.Column(scale=5):
                # Single-line textbox so pressing Enter submits directly
                question = gr.Textbox(
                    label="Ta question",
                    placeholder="Ex: Qu'est-ce qu'une clé étrangère ?",
                    lines=2,
                    show_label=True,
                )
            with gr.Column(scale=1, min_width=100):
                submit = gr.Button("Envoyer ", variant="primary", size="lg")


        answer = gr.Textbox(
            label=" Réponse",
            lines=10,
            interactive=False,   # read-only display
            show_copy_button=True,
        )

        with gr.Accordion(" Sources récupérées (cliquer pour voir)", open=False):
            sources = gr.Markdown()

        gr.Examples(
            examples=EXAMPLE_QUESTIONS,
            inputs=question,
            label="Exemples de questions",
        )

        submit.click(
            fn=respond,
            inputs=question,
            outputs=[answer, sources],
        )
        question.submit(
            fn=respond,
            inputs=question,
            outputs=[answer, sources],
        )

    return demo


if __name__ == "__main__":
    
    build_app().launch()