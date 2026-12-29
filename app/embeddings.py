import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_PATH = BASE_DIR / "data" / "code_chunks.json"
EMBEDDINGS_PATH = BASE_DIR / "data" / "embeddings.npy"
METADATA_PATH = BASE_DIR / "data" / "embedding_metadata.json"

MODEL_NAME = "all-MiniLM-L6-v2"


def main():

    print("Loading code chunks...")

    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    if not chunks:
        print("No code chunks found!")
        return

    print("Total code chunks:", len(chunks))

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Preparing text for embeddings...")

    texts = []

    for chunk in chunks:

        text = (
            f"Function: {chunk['name']}\n"
            f"Parameters: {chunk['parameters']}\n"
            f"File: {chunk['file']}\n"
            f"Calls: {', '.join(chunk['calls'])}\n"
            f"Code:\n{chunk['code']}"
        )

        texts.append(text)

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    np.save(EMBEDDINGS_PATH, embeddings)

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4)

    print("\nEmbeddings generated successfully!")
    print("Embedding shape:", embeddings.shape)

    print("Saved to:", EMBEDDINGS_PATH)
    print("Metadata saved to:", METADATA_PATH)


if __name__ == "__main__":
    main()