
import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_PATH = BASE_DIR / "data" / "code_chunks.json"
EMBEDDINGS_PATH = BASE_DIR / "data" / "embeddings.npy"
METADATA_PATH = BASE_DIR / "data" / "embedding_metadata.json"

MODEL_NAME = "all-MiniLM-L6-v2"


def prepare_embedding_text(chunk):
    """Create enriched searchable text for a code function."""

    name = chunk.get("name", "")
    language = chunk.get("language", "unknown")
    parameters = chunk.get("parameters", "")
    file_path = chunk.get("file", "")

    calls = chunk.get("calls", [])
    imports = chunk.get("imports", [])

    code = chunk.get("code", "")

    return f"""
Programming Language: {language}

Function Name: {name}

Function Parameters: {parameters}

File Location: {file_path}

Imported Libraries and Modules:
{', '.join(imports)}

Functions Called:
{', '.join(calls)}

Source Code:
{code}
"""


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

    print("\nPreparing enriched searchable text...")

    texts = [
        prepare_embedding_text(chunk)
        for chunk in chunks
    ]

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
        json.dump(
            {
                "model": MODEL_NAME,
                "functions": chunks
            },
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\nEmbeddings generated successfully!")
    print("Embedding shape:", embeddings.shape)
    print("Total indexed functions:", len(chunks))
    print("Saved to:", EMBEDDINGS_PATH)
    print("Metadata saved to:", METADATA_PATH)


if __name__ == "__main__":
    main()
