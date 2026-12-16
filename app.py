
import os

import gradio as gr

from src.chatbot import ChatBot, ChatError
from src.config import MODEL_NAME
from src.documents import DocumentError
from src.embeddings import EmbeddingGenerator
from src.knowledge_base import index_document
from src.prompts import MODES
from src.research import generate_research_summary
from src.tasks import TASKS


# --------------------------------------------------
# SHARED RESOURCES
# --------------------------------------------------

shared_client = ChatBot().client
generator = EmbeddingGenerator()

NO_DOCS = "No document loaded."


# --------------------------------------------------
# DOCUMENT MANAGEMENT
# --------------------------------------------------

def describe(knowledge_base):
    """Describe the currently loaded documents."""

    if not knowledge_base:
        return NO_DOCS

    counts = {}

    for chunk in knowledge_base:
        name = chunk["metadata"]["document_name"]
        counts[name] = counts.get(name, 0) + 1

    return "Loaded: " + ", ".join(
        f"{name} ({count} chunks)"
        for name, count in counts.items()
    )


def process_file(file, knowledge_base):
    """Process an uploaded PDF or TXT document."""

    knowledge_base = knowledge_base or []

    if file is None:
        return knowledge_base, "Please choose a PDF or TXT file first."

    path = file if isinstance(file, str) else file.name
    name = os.path.basename(path)

    if any(
        chunk["metadata"]["document_name"] == name
        for chunk in knowledge_base
    ):
        return knowledge_base, f"{name} is already loaded."

    try:
        new_chunks = index_document(path, generator)

    except DocumentError as e:
        return knowledge_base, str(e)

    except Exception as e:
        return (
            knowledge_base,
            f"Could not process {name} "
            f"({type(e).__name__}: {str(e)[:200]}).",
        )

    knowledge_base = knowledge_base + new_chunks

    return knowledge_base, describe(knowledge_base)


def clear_documents():
    """Clear all uploaded documents."""

    return [], NO_DOCS


# --------------------------------------------------
# SOURCE FORMATTING
# --------------------------------------------------

def format_sources(sources):
    """Format document source references."""

    seen = set()
    lines = []

    for source in sources:
        key = (
            source["document_name"],
            source["page"]
        )

        if key not in seen:
            seen.add(key)

            lines.append(
                f"- {source['document_name']}, "
                f"page {source['page']}"
            )

    return (
        "\n\n**Sources:**\n" + "\n".join(lines)
        if lines else ""
    )


# --------------------------------------------------
# RESEARCH ASSISTANT
# --------------------------------------------------

def summarize_research(knowledge_base):
    """Generate a structured research summary."""

    if not knowledge_base:
        return "Please upload and process a document first."

    try:
        result = generate_research_summary(
            chunks=knowledge_base,
            gemini_client=shared_client,
            model=MODEL_NAME
        )

        return (
            result["answer"]
            + format_sources(result["sources"])
        )

    except Exception as e:
        return (
            "Could not generate research summary.\n\n"
            f"Error: {type(e).__name__}: {str(e)[:200]}"
        )


# --------------------------------------------------
# STUDY TOOLS
# --------------------------------------------------

def run_study_task(task, knowledge_base):
    """Run a selected study task on uploaded documents."""

    if not knowledge_base:
        raise gr.Error("Please process a document first.")

    bot = ChatBot(client=shared_client)

    try:
        result = bot.run_task(task, knowledge_base)

    except ChatError as e:
        raise gr.Error(str(e))

    return (
        result["answer"]
        + format_sources(result["sources"])
    )


# --------------------------------------------------
# CHATBOT
# --------------------------------------------------

def respond(message, history, knowledge_base, mode):
    """Handle normal chat and document-based questions."""

    bot = ChatBot(client=shared_client)

    try:
        if knowledge_base:
            result = bot.send_with_knowledge(
                message,
                knowledge_base,
                generator,
                mode=mode
            )

            return (
                result["answer"]
                + format_sources(result["sources"])
            )

        bot.load_history(history)

        return bot.send(message)

    except ChatError as e:
        raise gr.Error(str(e))


# --------------------------------------------------
# GRADIO INTERFACE
# --------------------------------------------------

with gr.Blocks(
    title="Personal Knowledge & Learning Assistant",
    theme=gr.themes.Soft()
) as demo:

    # HEADER
    gr.Markdown(
        """
        # <span style="font-size: 1.35em;">Personal Knowledge & Learning Assistant</span>

        Your AI companion for learning, research and document exploration.
        """
    )

    knowledge_state = gr.State([])

    # DOCUMENT MANAGEMENT
    with gr.Accordion(
        "📁 Knowledge Base · Upload and manage documents",
        open=True
    ):

        gr.Markdown(
            "Upload PDF or TXT documents to use them across all assistant tools."
        )

        file_input = gr.File(
            label="Select document",
            file_types=[".pdf", ".txt"],
            height=90
        )

        with gr.Row():

            process_button = gr.Button(
                "Process document",
                variant="primary",
                size="sm"
            )

            clear_button = gr.Button(
                "Clear documents",
                size="sm"
            )

        status = gr.Textbox(
            label="Document status",
            value=NO_DOCS,
            interactive=False,
            lines=1
        )

    process_button.click(
        fn=process_file,
        inputs=[file_input, knowledge_state],
        outputs=[knowledge_state, status]
    )

    clear_button.click(
        fn=clear_documents,
        outputs=[knowledge_state, status]
    )

    # MAIN WORKSPACE
    with gr.Tabs():

        # CHAT TAB
        with gr.Tab("💬 Chat"):

            gr.Markdown(
                "### Chat with your AI assistant"
            )

            mode_input = gr.Dropdown(
                choices=list(MODES),
                value="General",
                label="Assistant mode",
                scale=1
            )

            gr.ChatInterface(
                fn=respond,
                additional_inputs=[
                    knowledge_state,
                    mode_input
                ],
                concurrency_limit=1
            )

        # RESEARCH TAB
        with gr.Tab("📚 Research"):

            gr.Markdown(
                """
                ### Research Assistant

                Generate structured summaries of uploaded research papers.

                Includes research objectives, methodology, key findings,
                limitations and plain-language takeaways.
                """
            )

            research_button = gr.Button(
                "Generate Research Summary",
                variant="primary",
                size="sm"
            )

            research_output = gr.Markdown()

            research_button.click(
                fn=summarize_research,
                inputs=[knowledge_state],
                outputs=[research_output]
            )

        # STUDY TOOLS TAB
        with gr.Tab("🎓 Study Tools"):

            gr.Markdown(
                """
                ### Study Tools

                Use your uploaded documents to support learning
                and understanding.
                """
            )

            task_input = gr.Dropdown(
                choices=list(TASKS),
                value="Summarise",
                label="Select a task"
            )

            task_button = gr.Button(
                "Run task",
                variant="primary",
                size="sm"
            )

            task_output = gr.Markdown()

            task_button.click(
                fn=run_study_task,
                inputs=[
                    task_input,
                    knowledge_state
                ],
                outputs=task_output
            )


if __name__ == "__main__":
    demo.launch()
