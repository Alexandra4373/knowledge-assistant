import pytest

from src.documents import chunk_pages, clean_text


def test_chunk_count():
    pages = [{"source": "a.txt", "page": 1, "text": "x" * 2500}]
    chunks = chunk_pages(pages, chunk_size=1000, overlap=200)
    assert len(chunks) == 3


def test_metadata_is_kept():
    pages = [{"source": "a.pdf", "page": 7, "text": "hello world " * 20}]
    chunks = chunk_pages(pages)
    assert chunks[0]["source"] == "a.pdf"
    assert chunks[0]["page"] == 7


def test_bad_overlap_raises():
    with pytest.raises(ValueError):
        chunk_pages([], chunk_size=100, overlap=100)


def test_clean_text_collapses_whitespace():
    assert clean_text("a    b\n\n\n\nc") == "a b\n\nc"
