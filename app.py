import os

import gradio as gr

from src.chatbot import ChatBot, ChatError
from src.documents import DocumentError
from src.embeddings import EmbeddingGenerator
from src.knowledge_base import index_document

shared_client = ChatBot().client
generator = EmbeddingGenerator()

NO_DOCS = "No document loaded."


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
        new_chunks = index_document(path, generator)
    except DocumentError as e:
        return knowledge_base, str(e)
    except Exception as e:
        return knowledge_base, f"Could not process {name} ({type(e).__name__}: {str(e)[:200]})."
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


def respond(message, history, knowledge_base):
    bot = ChatBot(client=shared_client)
    try:
        if knowledge_base:
            result = bot.send_with_knowledge(message, knowledge_base, generator)
            return result["answer"] + format_sources(result["sources"])
        bot.load_history(history)
        return bot.send(message)
    except ChatError as e:
        raise gr.Error(str(e))


with gr.Blocks(title="Personal Knowledge & Learning Assistant") as demo:
    gr.Markdown("# Personal Knowledge & Learning Assistant")
    knowledge_state = gr.State([])

    with gr.Row():
        file_input = gr.File(label="Upload a PDF or TXT file", file_types=[".pdf", ".txt"])
        status = gr.Textbox(label="Documents", value=NO_DOCS, interactive=False)

    with gr.Row():
        process_button = gr.Button("Process document", variant="primary")
        clear_button = gr.Button("Clear documents")

    process_button.click(
        process_file,
        inputs=[file_input, knowledge_state],
        outputs=[knowledge_state, status],
    )
    clear_button.click(clear_documents, outputs=[knowledge_state, status])

    gr.ChatInterface(
        fn=respond,
        additional_inputs=[knowledge_state],
        concurrency_limit=1,
    )

if __name__ == "__main__":
    demo.launch()