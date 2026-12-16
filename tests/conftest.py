import pytest


class FakeEmbedder:
    """Turns text into a tiny vector from keywords, so no API is needed."""

    def _vec(self, text):
        t = text.lower()
        return [float("python" in t), float("data" in t), float("cloud" in t)]

    def embed_text(self, text, task_type="RETRIEVAL_DOCUMENT"):
        return self._vec(text)

    def embed_texts(self, texts, task_type="RETRIEVAL_DOCUMENT", batch_size=50):
        return [self._vec(t) for t in texts]


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeModels:
    def __init__(self, text):
        self.text = text
        self.calls = []

    def generate_content(self, model, contents):
        if isinstance(contents, list):
            contents = list(contents)
        self.calls.append({"model": model, "contents": contents})
        return FakeResponse(self.text)


class FakeClient:
    def __init__(self, text="fake answer"):
        self.models = FakeModels(text)


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def fake_client():
    return FakeClient()


@pytest.fixture
def chunks(embedder):
    rows = [
        ("Python lists store items.", "python.pdf", 1),
        ("Data pipelines move data.", "data.pdf", 4),
        ("Cloud storage keeps files.", "cloud.pdf", 2),
    ]
    vectors = embedder.embed_texts([r[0] for r in rows])
    return [
        {
            "text": text,
            "embedding": vector,
            "metadata": {"document_name": name, "page": page},
        }
        for (text, name, page), vector in zip(rows, vectors)
    ]
