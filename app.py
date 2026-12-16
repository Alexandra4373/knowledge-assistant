import os

import gradio as gr

from src.chatbot import ChatBot, ChatError
from src.documents import DocumentError
from src.embeddings import EmbeddingGenerator
from src.knowledge_base import index_document
from src.prompts import MODES
from src.tasks import TASKS

shared_client = ChatBot().client
generator = EmbeddingGenerator()

NO_DOCS = "No document loaded."

MAX_CHUNKS = 600


# ---------- Documents ----------


def describe(knowledge_base):
    if not knowledge_base:
        return NO_DOCS

    counts = {}
    for chunk in knowledge_base:
        name = chunk["metadata"]["document_name"]
        counts[name] = counts.get(name, 0) + 1

    return "Loaded: " + ", ".join(f"{n} ({k} chunks)" for n, k in counts.items())


def process_file(file, knowledge_base):
    knowledge_base = knowledge_base or []

    if file is None:
        return knowledge_base, "Please choose a PDF or TXT file first."

    path = file if isinstance(file, str) else file.name
    name = os.path.basename(path)

    if any(c["metadata"]["document_name"] == name for c in knowledge_base):
        return knowledge_base, f"{name} is already loaded."

    try:
        new_chunks = index_document(path, generator,max_chunks=MAX_CHUNKS - len(knowledge_base))
    except DocumentError as e:
        return knowledge_base, str(e)
    except Exception :
        return (
            knowledge_base,
            f"Could not process {name}. Please try again in a minute.",
        )

    knowledge_base = knowledge_base + new_chunks
    return knowledge_base, describe(knowledge_base)


def clear_documents():
    return [], NO_DOCS


def format_sources(sources):
    seen, lines = set(), []

    for source in sources:
        key = (source["document_name"], source["page"])
        if key not in seen:
            seen.add(key)
            lines.append(f"- {source['document_name']}, page {source['page']}")

    return "\n\n**Sources:**\n" + "\n".join(lines) if lines else ""


# ---------- Tools ----------


def run_study_task(task, knowledge_base):
    if not knowledge_base:
        raise gr.Error("Please process a document first.")

    bot = ChatBot(client=shared_client)

    try:
        result = bot.run_task(task, knowledge_base)
    except ChatError as e:
        raise gr.Error(str(e))

    return result["answer"] + format_sources(result["sources"])


# ---------- Chat ----------


def respond(message, history, knowledge_base, mode):
    bot = ChatBot(client=shared_client)

    try:
        if knowledge_base:
            result = bot.send_with_knowledge(
                message, knowledge_base, generator, mode=mode, history=history
            )
            return result["answer"] + format_sources(result["sources"])

        bot.load_history(history)
        return bot.send(message)
    except ChatError as e:
        raise gr.Error(str(e))


# ---------- Interface ----------

with gr.Blocks(
    title="Personal Knowledge & Learning Assistant", theme=gr.themes.Soft()
) as demo:
    gr.Markdown("## Personal Knowledge & Learning Assistant")
    gr.Markdown(
        "Uploaded text is sent to Google's Gemini API to answer questions. "
        "Please don't upload sensitive documents."
    )
    knowledge_state = gr.State([])

    with gr.Accordion("📁 Documents", open=True):
        with gr.Row():
            file_input = gr.File(
                label="PDF or TXT", file_types=[".pdf", ".txt"], height=150, scale=2
            )
            with gr.Column(scale=3):
                status = gr.Textbox(
                    label="Status", value=NO_DOCS, interactive=False, lines=1
                )
                with gr.Row():
                    process_button = gr.Button(
                        "Process document", variant="primary", size="sm"
                    )
                    clear_button = gr.Button("Clear", size="sm")

    process_button.click(
        process_file,
        inputs=[file_input, knowledge_state],
        outputs=[knowledge_state, status],
    )
    clear_button.click(clear_documents, outputs=[knowledge_state, status])

    with gr.Tabs():
        with gr.Tab("💬 Chat"):
            mode_input = gr.Dropdown(
                choices=list(MODES), value="General", label="Assistant mode"
            )
            gr.ChatInterface(
                fn=respond,
                additional_inputs=[knowledge_state, mode_input],
                concurrency_limit=1,
            )

        with gr.Tab("🎓 Tools"):
            with gr.Row():
                task_input = gr.Dropdown(
                    choices=list(TASKS), value="Summarise", label="Task", scale=3
                )
                task_button = gr.Button("Run", variant="primary", scale=1)
            task_output = gr.Markdown()
            task_button.click(
                run_study_task,
                inputs=[task_input, knowledge_state],
                outputs=task_output,
            )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))   