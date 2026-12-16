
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

# Shared resources
shared_client = ChatBot().client
generator = EmbeddingGenerator()

NO_DOCS = "No document loaded."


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


def format_sources(sources):
    """Format source references for display."""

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


def summarize_research(knowledge_base):
    """
    Generate a structured research summary
    from uploaded document chunks.
    """

    if not knowledge_base:
        return "Please upload and process a document first."

    try:
        result = generate_research_summary(
            chunks=knowledge_base,
            gemini_client=shared_client,
            model=MODEL_NAME
        )

        answer = result["answer"]
        sources = result["sources"]

        return answer + format_sources(sources)

    except Exception as e:
        return (
            "Could not generate research summary.\n\n"
            f"Error: {type(e).__name__}: {str(e)[:200]}"
        )


def respond(message, history, knowledge_base, mode):
    """Handle chatbot messages."""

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

def run_study_task(task, knowledge_base):
    if not knowledge_base:
        raise gr.Error("Please process a document first.")
    bot = ChatBot(client=shared_client)
    try:
        result = bot.run_task(task, knowledge_base)
    except ChatError as e:
        raise gr.Error(str(e))
    return result["answer"] + format_sources(result["sources"])

with gr.Blocks(
    title="Personal Knowledge & Learning Assistant"
) as demo:

    gr.Markdown(
        "# Personal Knowledge & Learning Assistant"
    )

    gr.Markdown(
        "Upload documents, generate research summaries, "
        "and ask questions about your learning materials."
    )

    knowledge_state = gr.State([])

    # DOCUMENT MANAGEMENT
    gr.Markdown("## Document Management")

    with gr.Row():

        file_input = gr.File(
            label="Upload a PDF or TXT file",
            file_types=[".pdf", ".txt"]
        )

        status = gr.Textbox(
            label="Documents",
            value=NO_DOCS,
            interactive=False
        )

    with gr.Row():

        process_button = gr.Button(
            "Process document",
            variant="primary"
        )

        clear_button = gr.Button(
            "Clear documents"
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

    # ASSISTANT MODE
    mode_input = gr.Dropdown(
        choices=list(MODES),
        value="General",
        label="Assistant mode"
    )

    # RESEARCH ASSISTANT
    gr.Markdown("---")
    gr.Markdown("## Research Assistant")

    gr.Markdown(
        """
        Generate a structured summary of your uploaded
        research papers and learning materials.

        The summary covers research objectives, methodology,
        key findings, limitations, and plain-language takeaways.
        """
    )

    research_button = gr.Button(
        "Generate Research Summary",
        variant="primary"
    )

    research_output = gr.Markdown(
        label="Research Summary"
    )

    research_button.click(
        fn=summarize_research,
        inputs=[knowledge_state],
        outputs=[research_output]
    )

    # TASK
    gr.Markdown("## Study Tools")
    task_input = gr.Dropdown(choices=list(TASKS), value="Summarise", label="Task")
    task_button = gr.Button("Run task", variant="primary")
    task_output = gr.Markdown()
    task_button.click(
        run_study_task,
        inputs=[task_input, knowledge_state],
        outputs=task_output,
    )

    # DOCUMENT CHATBOT
    gr.Markdown("---")
    gr.Markdown("## Document Chatbot")

    gr.ChatInterface(
        fn=respond,
        additional_inputs=[
            knowledge_state,
            mode_input
        ],
        concurrency_limit=1
    )


if __name__ == "__main__":
    demo.launch()
