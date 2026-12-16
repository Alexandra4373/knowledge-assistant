from src.rag import build_rag_prompt, generate_rag_response


def test_prompt_contains_sources_question_and_mode(chunks):
    prompt = build_rag_prompt("What is a list?", chunks[:1], mode="Programming")
    assert "python.pdf" in prompt
    assert "Page: 1" in prompt
    assert "What is a list?" in prompt
    assert "programming tutor" in prompt


def test_prompt_is_none_without_chunks():
    assert build_rag_prompt("question", []) is None


def test_unknown_mode_falls_back_to_general(chunks):
    assert "MODE GUIDANCE" in build_rag_prompt("q", chunks[:1], mode="Nonsense")


def test_response_has_answer_and_sources(chunks, embedder, fake_client):
    result = generate_rag_response(
        "python", chunks, embedder, fake_client, model="test-model", top_k=1
    )
    assert result["answer"] == "fake answer"
    assert result["sources"] == [{"document_name": "python.pdf", "page": 1}]
    sent_prompt = fake_client.models.calls[0]["contents"]
    assert "Python lists store items." in sent_prompt
