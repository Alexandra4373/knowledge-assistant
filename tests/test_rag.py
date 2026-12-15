
from src.rag import build_rag_prompt


sample_chunks = [
    {
        "text": "Data engineers build and maintain data pipelines.",
        "metadata": {
            "document_name": "data_engineering.pdf",
            "page": 4
        }
    },
    {
        "text": "Data pipelines move data between systems.",
        "metadata": {
            "document_name": "data_engineering.pdf",
            "page": 5
        }
    }
]

question = "What do data engineers do?"

prompt = build_rag_prompt(question, sample_chunks)

print(prompt)
