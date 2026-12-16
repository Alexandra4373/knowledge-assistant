import pytest

from src.chatbot import ChatBot, ChatError


class BrokenModels:
    def generate_content(self, model, contents):
        raise ConnectionError("offline")


class BrokenClient:
    models = BrokenModels()


def test_send_keeps_conversation_history(fake_client):
    bot = ChatBot(client=fake_client)
    assert bot.send("hello") == "fake answer"
    assert len(bot.history) == 2
    bot.send("again")
    assert len(bot.history) == 4
    assert len(fake_client.models.calls[1]["contents"]) == 3


def test_reset_clears_history(fake_client):
    bot = ChatBot(client=fake_client)
    bot.send("hello")
    bot.reset()
    assert bot.history == []


@pytest.mark.parametrize("bad_input", ["", "   ", "x" * 5000])
def test_invalid_input_is_rejected(fake_client, bad_input):
    bot = ChatBot(client=fake_client)
    with pytest.raises(ChatError):
        bot.send(bad_input)
    assert fake_client.models.calls == []


def test_failed_call_does_not_corrupt_history():
    bot = ChatBot(client=BrokenClient())
    with pytest.raises(ChatError):
        bot.send("hi")
    assert bot.history == []


def test_knowledge_chat_requires_documents(fake_client, embedder):
    bot = ChatBot(client=fake_client)
    with pytest.raises(ChatError):
        bot.send_with_knowledge("python", [], embedder)


def test_knowledge_chat_returns_answer_and_sources(fake_client, embedder, chunks):
    bot = ChatBot(client=fake_client)
    result = bot.send_with_knowledge("python", chunks, embedder)
    assert result["answer"] == "fake answer"
    assert result["sources"]


def test_run_task_returns_answer_and_sources(fake_client, chunks):
    bot = ChatBot(client=fake_client)
    result = bot.run_task("Summarise", chunks)
    assert result["answer"] == "fake answer"
    assert result["sources"]
