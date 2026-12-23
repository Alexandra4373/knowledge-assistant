import pytest

from src.voice import VoiceError, speakable_text, transcribe_audio


class _Response:
    def __init__(self, text):
        self.text = text


class _Models:
    def __init__(self, text):
        self.text = text

    def generate_content(self, model, contents):
        return _Response(self.text)


class _Client:
    def __init__(self, text):
        self.models = _Models(text)


def test_speakable_removes_sources_and_markdown():
    answer = "**Lists** store `items`.\n\n**Sources:**\n- 📄 a.pdf · p. 3"
    assert speakable_text(answer) == "Lists store items."


def test_transcribe_returns_text(tmp_path):
    audio = tmp_path / "q.wav"
    audio.write_bytes(b"fake audio")
    assert transcribe_audio(_Client("  what is a list  "), str(audio)) == "what is a list"


def test_unsupported_format_raises(tmp_path):
    audio = tmp_path / "q.txt"
    audio.write_bytes(b"x")
    with pytest.raises(VoiceError):
        transcribe_audio(_Client("hi"), str(audio))


def test_empty_transcript_raises(tmp_path):
    audio = tmp_path / "q.wav"
    audio.write_bytes(b"fake audio")
    with pytest.raises(VoiceError):
        transcribe_audio(_Client(""), str(audio))