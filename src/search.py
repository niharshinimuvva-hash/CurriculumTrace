import json
import urllib.request
from pathlib import Path

import numpy as np

CHUNKS_PATH = Path("data/chunks.jsonl")
INDEX_PATH = Path("data/embeddings.npy")

OLLAMA_URL = "http://localhost:11434/api/embed"
MODEL = "nomic-embed-text"


def embed_query(query):
    payload = {
        "model": MODEL,
        "input": "search_query: " + query
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.loads(response.read().decode("utf-8"))

    vector = np.asarray(result["embeddings"][0], dtype=np.float32)
    return vector / max(np.linalg.norm(vector), 1e-12)


def search(query, top_k=5):
    with CHUNKS_PATH.open("r", encoding="utf-8") as file:
        chunks = [json.loads(line) for line in file if line.strip()]

    vectors = np.load(INDEX_PATH)

    if len(chunks) != len(vectors):
        raise ValueError("Chunk count and embedding count do not match.")

    query_vector = embed_query(query)

    scores = vectors @ query_vector
    best_indices = np.argsort(scores)[::-1][:top_k]

    for rank, index in enumerate(best_indices, start=1):
        item = chunks[index]

        print("\n" + "=" * 60)
        print(f"RANK {rank} | SIMILARITY: {scores[index]:.4f}")
        print(f"PDF PAGE: {item['pdf_page']}")
        print(f"CHUNK: {item['chunk_id']}")
        print("-" * 60)
        print(item["text"])


if __name__ == "__main__":
    question = input("Ask a question about the AICTE curriculum: ")
    search(question)
