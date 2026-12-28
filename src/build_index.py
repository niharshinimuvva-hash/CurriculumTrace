import json
import time
import urllib.request
from pathlib import Path

import numpy as np

CHUNKS_PATH = Path("data/chunks.jsonl")
INDEX_PATH = Path("data/embeddings.npy")

OLLAMA_URL = "http://localhost:11434/api/embed"
MODEL = "nomic-embed-text"
BATCH_SIZE = 16


def get_embeddings(texts):
    payload = {
        "model": MODEL,
        "input": texts
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(request, timeout=300) as response:
        result = json.loads(response.read().decode("utf-8"))

    return result["embeddings"]


def main():
    with CHUNKS_PATH.open("r", encoding="utf-8") as file:
        chunks = [json.loads(line) for line in file if line.strip()]

    if not chunks:
        raise ValueError("No document chunks found.")

    all_embeddings = []

    print(f"Building embeddings for {len(chunks)} chunks...")

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]

        texts = [
            "search_document: " + item["text"]
            for item in batch
        ]

        embeddings = get_embeddings(texts)
        all_embeddings.extend(embeddings)

        completed = min(start + len(batch), len(chunks))
        print(f"Processed {completed}/{len(chunks)} chunks")

    vectors = np.asarray(all_embeddings, dtype=np.float32)

    if vectors.ndim != 2 or len(vectors) != len(chunks):
        raise ValueError("Embedding count does not match chunk count.")

    # Normalize vectors for cosine similarity using dot product.
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(norms, 1e-12)

    np.save(INDEX_PATH, vectors)

    print("\nINDEX BUILD COMPLETE")
    print("Chunks:", len(chunks))
    print("Vector dimensions:", vectors.shape[1])
    print("Index saved:", INDEX_PATH)


if __name__ == "__main__":
    main()
