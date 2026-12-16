import os

import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("RUN_LIVE"), reason="live API tests are opt-in"
)


def test_chat_roundtrip():
    from src.chatbot import ChatBot

    assert ChatBot().send("Reply with the single word: pong")


def test_embedding_has_dimensions():
    from src.embeddings import EmbeddingGenerator

    assert len(EmbeddingGenerator().embed_text("hello")) > 0
