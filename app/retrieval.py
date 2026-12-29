
import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from app.call_graph import expand_results


MODEL_NAME = "all-MiniLM-L6-v2"


class CodeRetriever:

    def __init__(self):

        base_dir = Path(__file__).resolve().parent.parent

        embeddings_path = base_dir / "data" / "embeddings.npy"
        metadata_path = base_dir / "data" / "embedding_metadata.json"

        # Load embeddings
        self.embeddings = np.load(embeddings_path)

        # Load metadata
        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        if isinstance(self.metadata, dict):
            self.metadata = self.metadata.get("functions", [])

        if len(self.embeddings) != len(self.metadata):
            raise ValueError(
                "Embeddings and metadata size do not match."
            )

        # Load embedding model
        self.model = SentenceTransformer(MODEL_NAME)

        # Normalize embeddings
        norms = np.linalg.norm(
            self.embeddings,
            axis=1,
            keepdims=True
        )

        self.embeddings = (
            self.embeddings / np.maximum(norms, 1e-10)
        )

        print("CodeRetriever initialized successfully.")
        print("Total indexed functions:", len(self.metadata))

    # ---------------------------------
    # 1. NORMALIZE FUNCTION NAMES
    # ---------------------------------

    @staticmethod
    def normalize_name(name):

        return str(name).split("::")[-1].strip().lower()

    # ---------------------------------
    # 2. EXACT FUNCTION NAME SEARCH
    # ---------------------------------

    def search_by_function_name(self, function_name):

        target = self.normalize_name(function_name)

        results = []

        for item in self.metadata:

            name = self.normalize_name(
                item.get("name", "")
            )

            if name == target:

                result = dict(item)

                result["similarity"] = 1.0
                result["retrieval_type"] = "exact_name"

                results.append(result)

        return results

    # ---------------------------------
    # 3. DETECT FUNCTION NAME IN QUERY
    # ---------------------------------

    def detect_function_name(self, query):

        query_lower = query.lower()

        # Check longest names first to avoid partial matches.
        names = sorted(
            {
                item.get("name", "")
                for item in self.metadata
                if item.get("name")
            },
            key=len,
            reverse=True
        )

        for name in names:

            normalized = self.normalize_name(name)

            pattern = (
                r"(?<![a-zA-Z0-9_])"
                + re.escape(normalized)
                + r"\s*\("
            )

            if re.search(pattern, query_lower):

                return normalized

        return None

    # ---------------------------------
    # 4. SEMANTIC SEARCH
    # ---------------------------------

    def semantic_search(
        self,
        query,
        top_k=5,
        min_score=0.15
    ):

        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True
        )

        similarities = np.dot(
            self.embeddings,
            query_embedding
        )

        top_indices = np.argsort(
            similarities
        )[::-1]

        results = []

        for index in top_indices:

            score = float(similarities[index])

            if score < min_score:
                break

            result = dict(self.metadata[index])

            result["similarity"] = score
            result["retrieval_type"] = "semantic"

            results.append(result)

            if len(results) >= top_k:
                break

        return results

    # ---------------------------------
    # 5. MAIN SEARCH
    # ---------------------------------

    def search(
        self,
        query,
        top_k=5,
        min_score=0.15
    ):

        if not query or not query.strip():
            return []

        # First try exact function-name retrieval.
        function_name = self.detect_function_name(query)

        if function_name:

            exact_results = self.search_by_function_name(
                function_name
            )

            if exact_results:
                return exact_results

        # If no exact function match exists,
        # use semantic retrieval.
        return self.semantic_search(
            query,
            top_k=top_k,
            min_score=min_score
        )

    # ---------------------------------
    # 6. SEARCH WITH CALL GRAPH
    # ---------------------------------

    def search_with_graph(
        self,
        query,
        top_k=5,
        depth=1,
        min_score=0.15
    ):

        results = self.search(
            query,
            top_k=top_k,
            min_score=min_score
        )

        if not results:
            return []

        expanded_results = expand_results(
            results,
            self.metadata,
            depth=depth
        )

        return expanded_results
