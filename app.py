import os

import gradio as gr

from src.chatbot import ChatBot, ChatError
from src.documents import DocumentError
from src.embeddings import EmbeddingGenerator
from src.knowledge_base import index_document
from src.prompts import MODES
from src.tasks import TASKS
from src.voice import VoiceError, speakable_text, transcribe_audio

shared_client = ChatBot().client
generator = EmbeddingGenerator()

MAX_CHUNKS = 600

RESEARCH_TASKS = [t for t in ("Research summary", "Compare documents") if t in TASKS]
STUDY_TASKS = [
    t
    for t in ("Summarise", "Study notes", "Practice questions", "Explain simply")
    if t in TASKS
]

# ---------- Visual identity ----------

THEME = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="slate",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
)

CSS = """
.gradio-container { max-width: 1280px !important; margin: auto; }
#sidebar {
    background: var(--block-background-fill);
    border: 1px solid var(--border-color-primary);
    border-radius: 14px;
    padding: 16px;
    position: sticky;
    top: 12px;
    align-self: flex-start;
}
#brand h3 { margin: 0 0 2px 0; }
#tagline, #privacy, #hint {
    color: var(--body-text-color-subdued);
    font-size: 0.85em;
}
footer { display: none !important; }
"""


# ---------- Library ----------


def doc_stats(knowledge_base):
    docs = {}
    for chunk in knowledge_base:
        meta = chunk["metadata"]
        info = docs.setdefault(meta["document_name"], {"chunks": 0, "pages": set()})
        info["chunks"] += 1
        if isinstance(meta["page"], int):
            info["pages"].add(meta["page"])
    return docs


def library_markdown(knowledge_base):
    docs = doc_stats(knowledge_base)
    if not docs:
        return "_No documents yet. Add a PDF or TXT file to begin._"

    entries = []
    for name, info in docs.items():
        pages = info["pages"]
        where = f"pages {min(pages)}–{max(pages)}" if pages else "text file"
        entries.append(f"📄 **{name}**  \n{info['chunks']} chunks · {where}")
    return "\n\n".join(entries)


def library_view(knowledge_base):
    """The three values every library action must refresh."""
    return (
        knowledge_base,
        library_markdown(knowledge_base),
        gr.Dropdown(choices=list(doc_stats(knowledge_base)), value=None),
    )


def process_file(file, knowledge_base):
    knowledge_base = knowledge_base or []

    if file is None:
        gr.Warning("Please choose a PDF or TXT file first.")
        return (*library_view(knowledge_base), None)

    path = file if isinstance(file, str) else file.name
    name = os.path.basename(path)

    if any(c["metadata"]["document_name"] == name for c in knowledge_base):
        gr.Info(f"{name} is already in your library.")
        return (*library_view(knowledge_base), None)

    try:
        new_chunks = index_document(
            path, generator, max_chunks=MAX_CHUNKS - len(knowledge_base)
        )
    except DocumentError as e:
        gr.Warning(str(e))
        return (*library_view(knowledge_base), None)
    except Exception as e:
        print(f"process_file error: {type(e).__name__}: {e}")
        gr.Warning(f"Could not process {name}. Please try again in a minute.")
        return (*library_view(knowledge_base), None)

    knowledge_base = knowledge_base + new_chunks
    gr.Info(f"Added {name} ({len(new_chunks)} chunks).")
    return (*library_view(knowledge_base), None)


def remove_document(name, knowledge_base):
    knowledge_base = knowledge_base or []
    if not name:
        gr.Warning("Choose a document to remove.")
        return library_view(knowledge_base)

    kept = [c for c in knowledge_base if c["metadata"]["document_name"] != name]
    gr.Info(f"Removed {name}.")
    return library_view(kept)


def clear_documents():
    return library_view([])


# ---------- Citations ----------


def format_sources(sources):
    grouped = {}
    for source in sources:
        pages = grouped.setdefault(source["document_name"], set())
        if isinstance(source["page"], int):
            pages.add(source["page"])

    if not grouped:
        return ""

    lines = []
    for name, pages in grouped.items():
        if pages:
            page_list = ", ".join(str(p) for p in sorted(pages))
            lines.append(f"- 📄 **{name}** · p. {page_list}")
        else:
            lines.append(f"- 📄 **{name}**")

    return "\n\n**Sources:**\n" + "\n".join(lines)


# ---------- Tools ----------


def run_study_task(task, knowledge_base):
    if not knowledge_base:
        raise gr.Error("Add a document to your library first.")

    bot = ChatBot(client=shared_client)

    try:
        result = bot.run_task(task, knowledge_base)
    except ChatError as e:
        raise gr.Error(str(e))

    return result["answer"] + format_sources(result["sources"])


def build_tool_panel(task_names, button_label, knowledge_state):
    """One reusable panel, used by both the Research and Study tabs."""
    with gr.Row():
        task = gr.Dropdown(
            choices=task_names, value=task_names[0], label="Task", scale=3
        )
        run = gr.Button(button_label, variant="primary", scale=1)
    output = gr.Markdown()
    run.click(run_study_task, inputs=[task, knowledge_state], outputs=output)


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


def transcribe(audio_path):
    if not audio_path:
        return gr.Textbox()
    try:
        return transcribe_audio(shared_client, audio_path)
    except VoiceError as e:
        gr.Warning(str(e))
        return gr.Textbox()


def chat_turn(message, history, knowledge_base, mode, last_answer):
    message = (message or "").strip()
    history = history or []
    if not message:
        return history, "", last_answer

    answer = respond(message, history, knowledge_base, mode)
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]
    return history, "", speakable_text(answer)


def make_chatbot():
    try:
        return gr.Chatbot(type="messages", height=480)
    except TypeError:  # newer Gradio versions use this format by default
        return gr.Chatbot(height=480)


SPEAK_JS = """
(text) => {
  if (!text) return;
  const synth = window.speechSynthesis;
  synth.cancel();
  (text.match(/[^.!?\\n]+[.!?]*/g) || [text]).forEach((sentence) => {
    if (sentence.trim()) synth.speak(new SpeechSynthesisUtterance(sentence.trim()));
  });
}
"""
STOP_JS = "() => { window.speechSynthesis.cancel(); }"

# ---------- Interface ----------

with gr.Blocks(title="Knowledge Assistant", theme=THEME, css=CSS) as demo:
    knowledge_state = gr.State([])

    with gr.Row():
        # Sidebar: the library
        with gr.Column(scale=1, min_width=300, elem_id="sidebar"):
            gr.Markdown("### 📚 Knowledge Assistant", elem_id="brand")
            gr.Markdown("Chat with your documents, with sources.", elem_id="tagline")

            gr.Markdown("**Library**")
            library = gr.Markdown(library_markdown([]))
            file_input = gr.File(
                label="Add a PDF or TXT", file_types=[".pdf", ".txt"], height=120
            )
            add_button = gr.Button("Add to library", variant="primary")

            with gr.Accordion("Manage documents", open=False):
                doc_picker = gr.Dropdown(choices=[], value=None, label="Document")
                remove_button = gr.Button("Remove selected", size="sm")
                clear_button = gr.Button("Remove all", size="sm", variant="stop")

            gr.Markdown(
                "Uploaded text is sent to Google's Gemini API. "
                "Please don't upload sensitive documents.",
                elem_id="privacy",
            )

        # Main workspace
        with gr.Column(scale=4, min_width=480):
            with gr.Tabs():
                with gr.Tab("💬 Chat"):
                    gr.Markdown(
                        "Answers draw on your library when it has documents; "
                        "otherwise this is a general chat.",
                        elem_id="hint",
                    )
                    mode_input = gr.Dropdown(
                        choices=list(MODES), value="General", label="Assistant mode"
                    )
                    gr.ChatInterface(
                        fn=respond,
                        additional_inputs=[knowledge_state, mode_input],
                        concurrency_limit=1,
                    )

                with gr.Tab("🔬 Research"):
                    gr.Markdown(
                        "Structured analysis of papers: objectives, methods, "
                        "findings, limitations, and comparison across documents."
                    )
                    build_tool_panel(RESEARCH_TASKS, "Run analysis", knowledge_state)

                with gr.Tab("🎓 Study"):
                    gr.Markdown(
                        "Turn your materials into summaries, notes, practice "
                        "questions and simple explanations."
                    )
                    build_tool_panel(STUDY_TASKS, "Generate", knowledge_state)

    library_outputs = [knowledge_state, library, doc_picker]
    add_button.click(
        process_file,
        inputs=[file_input, knowledge_state],
        outputs=[*library_outputs, file_input],
    )
    remove_button.click(
        remove_document,
        inputs=[doc_picker, knowledge_state],
        outputs=library_outputs,
    )
    clear_button.click(clear_documents, outputs=library_outputs)


if __name__ == "__main__":
    demo.launch()

# server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860))
