import time

from google import genai
from google.genai import errors, types

from src.config import API_KEY

EMBEDDING_DIMS = 768


class EmbeddingGenerator:
    def __init__(self):
        if not API_KEY:
            raise ValueError("GEMINI_API_KEY is missing.")

        self.client = genai.Client(
            api_key=API_KEY,
            http_options=types.HttpOptions(timeout=60000),
        )
        self.model = "gemini-embedding-001"

    def embed_text(self, text, task_type="RETRIEVAL_DOCUMENT"):
        if not text or not text.strip():
            raise ValueError("Text cannot be empty.")
        return self._embed_batch([text], task_type)[0]

    def embed_texts(self, texts, task_type="RETRIEVAL_DOCUMENT", batch_size=50):
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            vectors.extend(self._embed_batch(batch, task_type))
        return vectors

    def _embed_batch(self, batch, task_type):
        for attempt in range(4):
            try:
                response = self.client.models.embed_content(
                    model=self.model,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type, output_dimensionality=EMBEDDING_DIMS
                    ),
                )
                return [item.values for item in response.embeddings]
            except errors.APIError as e:
                if e.code not in (429, 503) or attempt == 3:
                    raise
                time.sleep(15 * (attempt + 1))
