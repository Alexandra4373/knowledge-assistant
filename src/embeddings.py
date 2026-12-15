from google import genai
from google.genai import types

from src.config import API_KEY


class EmbeddingGenerator:
    def __init__(self):
        if not API_KEY:
            raise ValueError("GEMINI_API_KEY is missing.")

        self.client = genai.Client(api_key=API_KEY)
        self.model = "gemini-embedding-001"

    def embed_text(self, text, task_type="RETRIEVAL_DOCUMENT"):
        if not text or not text.strip():
            raise ValueError("Text cannot be empty.")

        response = self.client.models.embed_content(
            model=self.model,
            contents=text,
            config=types.EmbedContentConfig(task_type=task_type),
        )

        return response.embeddings[0].values

    def embed_texts(self, texts, task_type="RETRIEVAL_DOCUMENT", batch_size=50):
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = self.client.models.embed_content(
                model=self.model,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            vectors.extend(item.values for item in response.embeddings)
        return vectors