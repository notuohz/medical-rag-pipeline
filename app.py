"""
app.py

Optional Gradio web UI for the Medical RAG Pipeline.
Provides a clean browser-based interface for querying the system.

Usage:
    python app.py
    python app.py --share   # generates a public Gradio link
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import gradio as gr
from pipeline import run_rag


def format_sources(sources: list[dict]) -> str:
    """
    Format the source list as a readable markdown string for Gradio display.

    Args:
        sources: List of source dicts from run_rag().

    Returns:
        Markdown-formatted string of numbered citations.
    """
    if not sources:
        return "_No sources returned._"
    lines = []
    for i, src in enumerate(sources, 1):
        lines.append(
            f"**[{i}]** {src['title']}  \n"
            f"&nbsp;&nbsp;&nbsp;&nbsp;PMID: `{src['pmid']}` &nbsp;|&nbsp; "
            f"Year: {src['year']} &nbsp;|&nbsp; Score: {src['score']}"
        )
    return "\n\n".join(lines)


def query_rag(question: str, top_k: int) -> tuple[str, str]:
    """
    Gradio handler: runs the RAG pipeline and returns answer + sources.

    Args:
        question: Natural language question from the UI text box.
        top_k: Number of chunks to retrieve (from the slider).

    Returns:
        Tuple of (answer_text, sources_markdown).
    """
    question = question.strip()
    if not question:
        return "Please enter a question.", ""

    try:
        result = run_rag(question, top_k=int(top_k))
        answer = result["answer"]
        sources_md = format_sources(result["sources"])
        return answer, sources_md
    except FileNotFoundError as e:
        return (
            f"Setup error: {e}\n\nRun `python src/fetch_data.py` then `python src/ingest.py` first.",
            "",
        )
    except Exception as e:
        return f"An error occurred: {e}", ""


# ---------------------------------------------------------------------------
# Example queries shown in the Gradio UI
# ---------------------------------------------------------------------------
EXAMPLES = [
    ["What are the radiological findings of pneumonia on chest X-ray?", 5],
    ["How is pleural effusion identified on imaging?", 5],
    ["What deep learning models are used for chest X-ray classification?", 5],
    ["How does pneumothorax appear on a chest X-ray?", 5],
    ["What are the signs of tuberculosis on chest imaging?", 5],
]

# ---------------------------------------------------------------------------
# Build Gradio interface
# ---------------------------------------------------------------------------
with gr.Blocks(
    title="Medical RAG Pipeline",
) as demo:

    gr.Markdown(
        """
        # Medical RAG Pipeline
        ### Query 200+ PubMed abstracts on thoracic disease using natural language
        Answers are grounded in retrieved research abstracts and include source citations.
        """
    )

    with gr.Row():
        with gr.Column(scale=4):
            question_box = gr.Textbox(
                label="Your Question",
                placeholder="e.g. What are the radiological signs of pneumonia?",
                lines=2,
            )
        with gr.Column(scale=1):
            top_k_slider = gr.Slider(
                minimum=1,
                maximum=10,
                value=5,
                step=1,
                label="Sources to retrieve (top-k)",
            )

    submit_btn = gr.Button("Ask", variant="primary")

    with gr.Row():
        with gr.Column():
            answer_box = gr.Textbox(
                label="Answer",
                lines=8,
                interactive=False,
            )

    with gr.Row():
        with gr.Column():
            sources_box = gr.Markdown(label="Sources")

    gr.Examples(
        examples=EXAMPLES,
        inputs=[question_box, top_k_slider],
        outputs=[answer_box, sources_box],
        fn=query_rag,
        cache_examples=False,
        label="Example Questions",
    )

    submit_btn.click(
        fn=query_rag,
        inputs=[question_box, top_k_slider],
        outputs=[answer_box, sources_box],
    )

    # Also trigger on Enter key in the question box
    question_box.submit(
        fn=query_rag,
        inputs=[question_box, top_k_slider],
        outputs=[answer_box, sources_box],
    )

    gr.Markdown(
        """
        ---
        **Stack:** SentenceTransformers `all-MiniLM-L6-v2` · ChromaDB · OpenAI GPT-3.5 / Flan-T5
        **Data:** PubMed abstracts — thoracic disease & chest X-ray diagnosis
        """
    )


def main() -> None:
    """Launch the Gradio app. Pass --share for a public URL."""
    share = "--share" in sys.argv
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=share,
        show_error=True,
        theme=gr.themes.Soft(),
        css=".gradio-container { max-width: 900px; margin: auto; }",
    )
    print("[App] Gradio UI running at http://localhost:7860")


if __name__ == "__main__":
    main()
