import os

from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-3.8-flash"
FALLBACK_MODEL = "gemini-3.5-flash-lite"
TRANSCRIBE_MODEL = FALLBACK_MODEL
