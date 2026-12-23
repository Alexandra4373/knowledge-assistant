import os

import gradio as gr

from src.chatbot import ChatBot, ChatError
from src.documents import DocumentError
from src.embeddings import EmbeddingGenerator
from src.knowledge_base import index_document
from src.prompts import MODES
from src.tasks import TASKS
from src.voice import VoiceError, transcribe_audio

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
#upload-title { text-align: center; }
#tagline, #privacy, #hint {
    color: var(--body-text-color-subdued);
    font-size: 0.85em;
}
footer { display: none !important; }

/* Message bar: clean rounded rectangle with a thin-line microphone */
#chat-bar,
#chat-bar .full-container {
    border-radius: 12px !important;
}
#chat-bar {
    border: 1px solid var(--border-color-primary) !important;
    box-shadow: none !important;
}
#chat-bar:focus-within {
    border-color: var(--primary-500) !important;
    box-shadow: 0 0 0 2px rgba(79, 70, 229, 0.25) !important;
}
#chat-bar .submit-button {
    border-radius: 8px !important;
    background: var(--primary-600) !important;
    color: white !important;
}
#chat-bar .submit-button:hover {
    background: var(--primary-500) !important;
}
#chat-bar .mic-button,
#chat-bar button[aria-label*="icrophone" i],
#chat-bar button[aria-label*="ecord" i] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    border-radius: 8px !important;
    width: 38px;
    height: 38px;
}
#chat-bar .mic-button svg,
#chat-bar button[aria-label*="icrophone" i] svg,
#chat-bar button[aria-label*="ecord" i] svg {
    display: none !important;
}
#chat-bar .mic-button::before,
#chat-bar button[aria-label*="icrophone" i]::before,
#chat-bar button[aria-label*="ecord" i]::before {
    content: "";
    display: block;
    width: 22px;
    height: 22px;
    margin: auto;
    background: url("data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23d9a441' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'><rect x='9' y='3' width='6' height='11' rx='3'/><path d='M5 11a7 7 0 0 0 14 0'/><path d='M12 18v3'/></svg>") center / contain no-repeat;
}
#chat-bar .mic-button:hover,
#chat-bar button[aria-label*="icrophone" i]:hover,
#chat-bar button[aria-label*="ecord" i]:hover {
    background: rgba(217, 164, 65, 0.15) !important;
}
"""

SPEAK_JS = r"""
(history) => {
  const synth = window.speechSynthesis;
  synth.cancel();
  const items = history || [];
  let last = null;
  for (let i = items.length - 1; i >= 0; i--) {
    const m = items[i];
    if (Array.isArray(m)) {
      if (typeof m[1] === "string") { last = m[1]; break; }
    } else if (m && m.role === "assistant" && typeof m.content === "string") {
      last = m.content;
      break;
    }
  }
  if (!last) return;
  const text = last
    .split("\n\n**Sources:**")[0]
    .replace(/```[\s\S]*?```/g, " code omitted. ")
    .replace(/\[(.*?)\]\(.*?\)/g, "$1")
    .replace(/🎤[^\n]*\n*/g, "")
    .replace(/[*_`#>]/g, "")
    .trim();
  (text.match(/[^.!?\n]+[.!?]*/g) || [text]).forEach((s) => {
    if (s.trim()) synth.speak(new SpeechSynthesisUtterance(s.trim()));
  });
}
"""
STOP_JS = "() => { window.speechSynthesis.cancel(); }"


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


# ---------- Chat (typed or spoken) ----------


def message_parts(message):
    """Split a chat-bar message into its typed text and attached files."""
    if isinstance(message, dict):
        return (message.get("text") or "").strip(), message.get("files") or []
    return str(message or "").strip(), []


def file_path(item):
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        return item.get("path")
    return getattr(item, "path", None)


def text_only_history(history):
    """Keep only text messages, so audio attachments never reach the prompts."""
    cleaned = []
    for item in history or []:
        if isinstance(item, dict):
            pairs = [(item.get("role"), item.get("content"))]
        else:
            pairs = [("user", item[0]), ("assistant", item[1])]
        for role, content in pairs:
            if isinstance(content, str) and content.strip():
                cleaned.append({"role": role, "content": content})
    return cleaned


def respond(message, history, knowledge_base, mode):
    text, files = message_parts(message)

    heard = ""
    if files:
        path = file_path(files[0])
        if not path:
            raise gr.Error("Could not read the recording. Please try again.")
        try:
            spoken = transcribe_audio(shared_client, path)
        except VoiceError as e:
            raise gr.Error(str(e))
        heard = f"🎤 *Heard:* {spoken}\n\n"
        text = f"{text} {spoken}".strip()

    if not text:
        raise gr.Error("Type or record a question first.")

    history = text_only_history(history)
    bot = ChatBot(client=shared_client)

    try:
        if knowledge_base:
            result = bot.send_with_knowledge(
                text, knowledge_base, generator, mode=mode, history=history
            )
            return heard + result["answer"] + format_sources(result["sources"])

        bot.load_history(history)
        return heard + bot.send(text)
    except ChatError as e:
        raise gr.Error(str(e))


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
            gr.Markdown("**Add a PDF or TXT**", elem_id="upload-title")
            file_input = gr.File(
                show_label=False, file_types=[".pdf", ".txt"], height=130
            )
            add_button = gr.Button("Add to library", variant="primary")

            with gr.Accordion("Manage documents", open=False):
                doc_picker = gr.Dropdown(choices=[], value=None, label="Document")
                remove_button = gr.Button("Remove selected", size="sm")
                clear_button = gr.Button("Remove all", size="sm", variant="stop")

            gr.Markdown(
                "Uploaded text and voice recordings are sent to Google's Gemini "
                "API. Please don't share sensitive material.",
                elem_id="privacy",
            )

        # Main workspace
        with gr.Column(scale=4, min_width=480):
            with gr.Tabs():
                with gr.Tab("💬 Chat"):
                    gr.Markdown(
                        "Type, or tap the 🎤 in the message bar, then Send. Answers "
                        "draw on your library when it has documents.",
                        elem_id="hint",
                    )
                    mode_input = gr.Dropdown(
                        choices=list(MODES), value="General", label="Assistant mode"
                    )
                    chat = gr.ChatInterface(
                        fn=respond,
                        multimodal=True,
                        textbox=gr.MultimodalTextbox(
                            elem_id="chat-bar",
                            sources=["microphone"],
                            file_count="single",
                            placeholder="Ask about your documents: type or use the mic",
                            show_label=False,
                        ),
                        additional_inputs=[knowledge_state, mode_input],
                        concurrency_limit=1,
                    )
                    with gr.Row():
                        speak = gr.Button("🔊 Read last answer", size="sm")
                        stop = gr.Button("⏹ Stop", size="sm")
                    speak.click(fn=None, inputs=[chat.chatbot], outputs=None, js=SPEAK_JS)
                    stop.click(fn=None, inputs=None, outputs=None, js=STOP_JS)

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