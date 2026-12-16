import pytest

from src.similarity import cosine_similarity


@pytest.mark.parametrize(
    "a, b, expected",
    [([1, 2, 3], [2, 4, 6], 1.0), ([1, 0], [0, 1], 0.0), ([1, 0], [-1, 0], -1.0)],
)
def test_known_values(a, b, expected):
    assert cosine_similarity(a, b) == pytest.approx(expected)


def test_different_dimensions_raise():
    with pytest.raises(ValueError):
        cosine_similarity([1, 2], [1, 2, 3])


def test_zero_vector_raises():
    with pytest.raises(ValueError):
        cosine_similarity([0, 0], [1, 2])
