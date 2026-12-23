import os
import re

from google.genai import errors, types

from src.config import TRANSCRIBE_MODEL

MAX_AUDIO_BYTES = 5 * 1024 * 1024
MIME_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
    ".aiff": "audio/aiff",
}
TRANSCRIBE_PROMPT = (
    "Transcribe this audio exactly as spoken. Return only the transcript, "
    "with no commentary. If there is no speech, return nothing."
)


class VoiceError(Exception):
    """Raised when audio can't be processed. Its text is safe to show the user."""


def transcribe_audio(client, path):
    extension = os.path.splitext(path)[1].lower()
    mime_type = MIME_TYPES.get(extension)
    if mime_type is None:
        raise VoiceError(f"Unsupported audio format '{extension}'.")
    if os.path.getsize(path) > MAX_AUDIO_BYTES:
        raise VoiceError("Recording is too long. Please keep questions short.")

    with open(path, "rb") as f:
        data = f.read()

    try:
        response = client.models.generate_content(
            model=TRANSCRIBE_MODEL,
            contents=[
                types.Part.from_bytes(data=data, mime_type=mime_type),
                TRANSCRIBE_PROMPT,
            ],
        )
    except errors.APIError as e:
        if e.code == 429:
            raise VoiceError("Rate limit reached. Wait a minute and try again.")
        raise VoiceError(f"Transcription failed (API error {e.code}).")
    except Exception as e:
        raise VoiceError(f"Transcription failed ({type(e).__name__}).")

    text = (response.text or "").strip()
    if not text:
        raise VoiceError("I couldn't hear any speech. Try again closer to the mic.")
    return text


def speakable_text(answer):
    """Strip sources and markdown so the answer reads naturally aloud."""
    text = answer.split("\n\n**Sources:**")[0]
    text = re.sub(r"```.*?```", " (code omitted) ", text, flags=re.S)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
    text = re.sub(r"[*_`#>]", "", text)
    return text.strip()
