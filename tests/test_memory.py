from src.memory import build_retrieval_query, history_to_text

HISTORY = [
    {"role": "user", "content": "What are Python lists?"},
    {"role": "assistant", "content": "Lists store items.\n\n**Sources:**\n- a.pdf"},
]


def test_short_followup_uses_previous_question():
    query = build_retrieval_query("explain that simply", HISTORY)
    assert "Python lists" in query


def test_long_question_is_unchanged():
    question = "How do dictionaries differ from sets in terms of lookup speed?"
    assert build_retrieval_query(question, HISTORY) == question


def test_sources_are_stripped_from_history():
    assert "a.pdf" not in history_to_text(HISTORY)


def test_question_without_history_is_unchanged():
    assert build_retrieval_query("explain that simply", []) == "explain that simply"
