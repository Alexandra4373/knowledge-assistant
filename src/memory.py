MAX_MESSAGES = 6
MAX_CHARS_PER_MESSAGE = 1200
SHORT_QUESTION_WORDS = 8


def _clean(content):
    if isinstance(content, list):
        content = "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        )
    text = str(content or "")
    text = text.split("\n\n**Sources:**")[0]
    return text.strip()[:MAX_CHARS_PER_MESSAGE]


def _as_pairs(history):
    pairs = []
    for item in history:
        if isinstance(item, dict):
            pairs.append((item["role"], item["content"]))
        else:
            pairs.append(("user", item[0]))
            pairs.append(("assistant", item[1]))
    return pairs


def recent_messages(history):
    messages = []
    for role, content in _as_pairs(history or []):
        text = _clean(content)
        if text:
            messages.append((role, text))
    return messages[-MAX_MESSAGES:]


def history_to_text(history):
    lines = []
    for role, text in recent_messages(history):
        label = "User" if role == "user" else "Assistant"
        lines.append(f"{label}: {text}")
    return "\n".join(lines)


def build_retrieval_query(question, history):
    if len(question.split()) > SHORT_QUESTION_WORDS:
        return question
    previous = [text for role, text in recent_messages(history) if role == "user"]
    if not previous:
        return question
    return f"{previous[-1]} {question}"
