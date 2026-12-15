def __init__(self):
    if not API_KEY:
        raise ValueError("GEMINI_API_KEY is missing. Check your .env file.")
    self.client = genai.Client(
        api_key=API_KEY,
        http_options=types.HttpOptions(timeout=30000),
    )
    self.history = []
