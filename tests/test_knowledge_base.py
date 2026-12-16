import pytest

from src.documents import DocumentError
from src.knowledge_base import index_document


def test_index_txt_builds_metadata(tmp_path, embedder):
    path = tmp_path / "notes.txt"
    path.write_text("Python is great for data work. " * 10, encoding="utf-8")
    indexed = index_document(str(path), embedder)
    assert indexed
    assert indexed[0]["metadata"]["document_name"] == "notes.txt"
    assert indexed[0]["metadata"]["page"] == "N/A"
    assert len(indexed[0]["embedding"]) == 3


def test_unsupported_file_type_raises(tmp_path, embedder):
    path = tmp_path / "file.docx"
    path.write_text("some text that is long enough to pass " * 5)
    with pytest.raises(DocumentError):
        index_document(str(path), embedder)


def test_tiny_file_raises(tmp_path, embedder):
    path = tmp_path / "tiny.txt"
    path.write_text("hi")
    with pytest.raises(DocumentError):
        index_document(str(path), embedder)


def test_too_many_chunks_raises(tmp_path, embedder):
    path = tmp_path / "big.txt"
    path.write_text("Python is great for data work. " * 200)
    with pytest.raises(DocumentError):
        index_document(str(path), embedder, max_chunks=2)
