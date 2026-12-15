from google import genai

from src.config import API_KEY, MODEL_NAME

client = genai.Client(api_key=API_KEY)

response = client.models.generate_content(
    model=MODEL_NAME,
    contents="In one sentence, what is RAG in AI?",
)

print(response.text)
