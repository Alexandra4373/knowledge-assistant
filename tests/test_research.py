
from types import SimpleNamespace

import pytest

from src.research import (
    build_research_summary_prompt,
    generate_research_summary,
)


@pytest.fixture
def sample_chunks():
    return [
        {
            "text": "The study investigates machine learning adoption.",
            "metadata": {
                "document_name": "research.pdf",
                "page": 1,
            },
        },
        {
            "text": "The researchers used a quantitative methodology.",
            "metadata": {
                "document_name": "research.pdf",
                "page": 2,
            },
        },
    ]


def test_build_research_summary_prompt(sample_chunks):
    prompt = build_research_summary_prompt(sample_chunks)

    assert "Research objective" in prompt
    assert "Methodology" in prompt
    assert "Key findings" in prompt
    assert "Limitations" in prompt
    assert "research.pdf" in prompt
    assert "machine learning adoption" in prompt


def test_empty_chunks_raise_error():
    with pytest.raises(ValueError):
        build_research_summary_prompt([])


def test_invalid_context_limit(sample_chunks):
    with pytest.raises(ValueError):
        build_research_summary_prompt(
            sample_chunks,
            max_context_chars=0
        )


def test_generate_research_summary(sample_chunks):

    mock_response = SimpleNamespace(
        text="The research investigates machine learning adoption."
    )

    mock_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: mock_response
        )
    )

    result = generate_research_summary(
        chunks=sample_chunks,
        gemini_client=mock_client,
        model="test-model",
    )

    assert "answer" in result
    assert "sources" in result
    assert len(result["sources"]) == 2
    assert result["sources"][0]["document_name"] == "research.pdf"
