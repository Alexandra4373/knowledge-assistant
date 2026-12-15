
import numpy as np


def cosine_similarity(vector_a, vector_b):
    """
    Calculate cosine similarity between two vectors.
    """

    # Convert input vectors into NumPy arrays
    vector_a = np.array(vector_a, dtype=float)
    vector_b = np.array(vector_b, dtype=float)

    # Ensure both vectors have the same dimensions
    if vector_a.shape != vector_b.shape:
        raise ValueError("Both vectors must have the same dimensions.")

    # Calculate the dot product
    dot_product = np.dot(vector_a, vector_b)

    # Calculate the magnitude of each vector
    magnitude_a = np.linalg.norm(vector_a)
    magnitude_b = np.linalg.norm(vector_b)

    # Prevent division by zero
    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("Cosine similarity is undefined for zero vectors.")

    # Calculate cosine similarity
    similarity = dot_product / (magnitude_a * magnitude_b)

    return float(similarity)
