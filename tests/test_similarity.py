
from src.similarity import cosine_similarity


# Test 1: Identical direction
score = cosine_similarity([1, 2, 3], [2, 4, 6])
print("Test 1:", score)

# Test 2: Perpendicular vectors
score = cosine_similarity([1, 0], [0, 1])
print("Test 2:", score)

# Test 3: Opposite directions
score = cosine_similarity([1, 0], [-1, 0])
print("Test 3:", score)

# Test 4: Different dimensions
try:
    cosine_similarity([1, 2], [1, 2, 3])
except ValueError as error:
    print("Test 4:", error)

# Test 5: Zero vector
try:
    cosine_similarity([0, 0], [1, 2])
except ValueError as error:
    print("Test 5:", error)
