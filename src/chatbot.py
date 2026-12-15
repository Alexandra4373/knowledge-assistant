import time
from google import genai
from google.genai import errors, types
from src.config import API_KEY, MODEL_NAME, FALLBACK_MODEL

MAX_INPUT_CHARS = 4000


class ChatError(Exception):
    """Raised when a message can't be processed. Its text is safe to show to the user."""


class ChatBot:
    def __init__(self):
        if not API_KEY:
            raise ValueError("GEMINI_API_KEY is missing. Check your .env file.")
        self.client = genai.Client(api_key=API_KEY)
        self.history = []

    def reset(self):
        self.history = []

    def _generate(self):
    last_error = None
    for model in (MODEL_NAME, FALLBACK_MODEL):
        for attempt in range(2):
            try:
                response = self.client.models.generate_content(
                    model=model, contents=self.history
                )
                return response.text
            except errors.APIError as e:
                last_error = e
                if e.code not in (429, 500, 503):
                    raise
                time.sleep(2 ** attempt)
    raise last_error

    def send(self, user_input):
        user_input = user_input.strip()
        if not user_input:
            raise ChatError("Please type a message.")
        if len(user_input) > MAX_INPUT_CHARS:
            raise ChatError(f"Message too long (limit is {MAX_INPUT_CHARS} characters).")

        self.history.append(types.Content(role="user", parts=[types.Part(text=user_input)]))
        try:
            reply = self._generate()
        except errors.APIError as e:
            self.history.pop()
            if e.code == 429:
                raise ChatError("Rate limit reached. Wait a minute and try again.")
            raise ChatError(f"Gemini API error ({e.code}). Please try again.")
        except Exception:
            self.history.pop()
            raise ChatError(f"Connection problem ({type(e).__name__}). Please try again.")

        if not reply:
            self.history.pop()
            raise ChatError("Gemini returned no text (it may have been blocked). Try rephrasing.")

        self.history.append(types.Content(role="model", parts=[types.Part(text=reply)]))
        return reply