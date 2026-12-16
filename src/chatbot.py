
import time

from google import genai
from google.genai import errors, types

from src.config import API_KEY, FALLBACK_MODEL, MODEL_NAME
from src.rag import generate_rag_response
from src.tasks import build_task_prompt, sample_chunks

MAX_INPUT_CHARS = 4000


class ChatError(Exception):
    """Raised when a message cannot be processed."""


def _to_text(content):
    """Convert Gradio message content into plain text."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict)
            else str(part)
            for part in content
        )

    return str(content or "")


class ChatBot:

    def __init__(self, client=None):

        if client is None:
            if not API_KEY:
                raise ValueError(
                    "GEMINI_API_KEY is missing. Check your .env file."
                )

            client = genai.Client(api_key=API_KEY)

        self.client = client
        self.history = []

    def load_history(self, messages):
        """Load previous Gradio conversation messages."""

        self.history = []

        for item in messages:

            if isinstance(item, dict):
                pairs = [(item["role"], item["content"])]

            else:
                pairs = [
                    ("user", item[0]),
                    ("assistant", item[1])
                ]

            for role, content in pairs:

                text = _to_text(content)

                if text:
                    gemini_role = (
                        "user" if role == "user" else "model"
                    )

                    self.history.append(
                        types.Content(
                            role=gemini_role,
                            parts=[types.Part(text=text)]
                        )
                    )

    def reset(self):
        """Clear conversation history."""

        self.history = []

    def _generate(self):
        """Generate a response with model fallback and retries."""

        last_error = None

        models = list(dict.fromkeys(
            [MODEL_NAME, FALLBACK_MODEL]
        ))

        for model in models:

            for attempt in range(2):

                try:
                    response = self.client.models.generate_content(
                        model=model,
                        contents=self.history
                    )

                    return response.text

                except errors.APIError as e:

                    last_error = e

                    if e.code not in (429, 500, 503):
                        raise

                    time.sleep(2 ** attempt)

        raise last_error

    def send(self, user_input):
        """Handle a normal conversation without document retrieval."""

        user_input = user_input.strip()

        if not user_input:
            raise ChatError("Please type a message.")

        if len(user_input) > MAX_INPUT_CHARS:
            raise ChatError(
                f"Message too long (limit is {MAX_INPUT_CHARS} characters)."
            )

        self.history.append(
            types.Content(
                role="user",
                parts=[types.Part(text=user_input)]
            )
        )

        try:
            reply = self._generate()

        except errors.APIError as e:

            self.history.pop()

            if e.code == 429:
                raise ChatError(
                    "Rate limit reached. Wait a minute and try again."
                )

            raise ChatError(
                f"Gemini API error ({e.code}). Please try again."
            )

        except Exception as e:

            self.history.pop()

            raise ChatError(
                f"Connection problem ({type(e).__name__}). Please try again."
            )

        if not reply:
            self.history.pop()

            raise ChatError(
                "Gemini returned no text. Try rephrasing your question."
            )

        self.history.append(
            types.Content(
                role="model",
                parts=[types.Part(text=reply)]
            )
        )

        return reply

    def send_with_knowledge(
        self,
        user_input,
        chunks,
        embedding_generator,
        top_k=3,
        mode="General"
    ):
        """
        Generate an answer using retrieved document context.
        """

        user_input = user_input.strip()

        if not user_input:
            raise ChatError("Please type a message.")

        if len(user_input) > MAX_INPUT_CHARS:
            raise ChatError(
                f"Message too long (limit is {MAX_INPUT_CHARS} characters)."
            )

        if not chunks:
            raise ChatError(
                "Please upload a document before using knowledge chat."
            )

        try:

            result = generate_rag_response(
                question=user_input,
                chunks=chunks,
                embedding_generator=embedding_generator,
                gemini_client=self.client,
                model=MODEL_NAME,
                top_k=top_k,
                mode=mode
            )

        except errors.APIError as e:

            if e.code == 429:
                raise ChatError(
                    "Rate limit reached. Please wait and try again."
                )

            raise ChatError(
                f"Gemini API error ({e.code}). Please try again."
            )

        except Exception as e:

            raise ChatError(
                f"Knowledge processing problem ({type(e).__name__}): "
                f"{str(e)[:200]}"
            )

        answer = result.get("answer")

        if not answer:
            raise ChatError("Gemini returned an empty response.")

        return result

    def summarize_research(self, chunks):
        """Summarize uploaded research material and return its sources."""
        if not chunks:
            raise ChatError(
                "Please upload a research document before requesting a summary."
            )

        try:
            result = generate_research_summary(
                chunks=chunks,
                gemini_client=self.client,
                model=MODEL_NAME,
            )
        except errors.APIError as e:
            if e.code == 429:
                raise ChatError(
                    "Rate limit reached. Please wait and try again."
                )

            raise ChatError(
                f"Gemini API error ({e.code}). Please try again."
            )
        except Exception as e:
            raise ChatError(
                f"Research summary problem ({type(e).__name__})."
            )

        if not result.get("answer"):
            raise ChatError("Gemini returned an empty research summary.")

        return result

    def run_task(self, task_name, chunks):
        """Run a whole-document task (summary, notes, questions...)."""
        if not chunks:
            raise ChatError("Please process a document first.")

        selected = sample_chunks(chunks)
        prompt = build_task_prompt(task_name, selected)
        self.history = [types.Content(role="user", parts=[types.Part(text=prompt)])]

        try:
            answer = self._generate()
        except errors.APIError as e:
            if e.code == 429:
                raise ChatError("Rate limit reached. Please wait and try again.")
            raise ChatError(f"Gemini API error ({e.code}). Please try again.")
        except Exception as e:
            raise ChatError(f"Task failed ({type(e).__name__}). Please try again.")

        if not answer:
            raise ChatError("Gemini returned an empty response.")

        sources = [
            {
                "document_name": c["metadata"]["document_name"],
                "page": c["metadata"]["page"],
            }
            for c in selected
        ]
        return {"answer": answer, "sources": sources}