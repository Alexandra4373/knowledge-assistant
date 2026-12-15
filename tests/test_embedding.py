from src.embeddings import EmbeddingGenerator

# Create the embedding generator
generator = EmbeddingGenerator()

# Sample text
text = "Python functions allow code to be reused."

# Generate embedding
vector = generator.embed_text(text)

# Inspect the result
print("Embedding generated successfully!")
print("Vector type:", type(vector))
print("Vector dimensions:", len(vector))
print("First five values:", vector[:5])
