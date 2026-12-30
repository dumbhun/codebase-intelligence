
import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from app.call_graph import expand_results


MODEL_NAME = "all-MiniLM-L6-v2"


# =====================================================
# SOFTWARE ENGINEERING QUERY DICTIONARY
# =====================================================

QUERY_DICTIONARY = {
    "bug": [
        "error",
        "incorrect logic",
        "unexpected behavior",
        "edge case",
        "exception",
        "failure",
        "invalid condition",
    ],

    "performance": [
        "optimization",
        "slow execution",
        "time complexity",
        "inefficient algorithm",
        "bottleneck",
        "unnecessary computation",
    ],

    "memory": [
        "memory leak",
        "memory allocation",
        "deallocation",
        "heap",
        "stack",
        "buffer",
        "memory management",
    ],

    "security": [
        "vulnerability",
        "unsafe input",
        "input validation",
        "authentication",
        "authorization",
        "injection",
    ],

    "database": [
        "query",
        "transaction",
        "index",
        "connection",
        "database operation",
        "data persistence",
    ],

    "concurrency": [
        "thread",
        "parallel execution",
        "race condition",
        "deadlock",
        "mutex",
        "synchronization",
        "locking",
    ],

    "testing": [
        "unit test",
        "test case",
        "assertion",
        "validation",
        "boundary condition",
    ],

    "file handling": [
        "file read",
        "file write",
        "input output",
        "serialization",
        "deserialization",
    ],

    "architecture": [
        "system design",
        "module interaction",
        "dependencies",
        "class relationships",
        "program structure",
        "control flow",
    ],

    "code quality": [
        "readability",
        "maintainability",
        "duplicate code",
        "code complexity",
        "refactoring",
    ],
}


class CodeRetriever:

    def __init__(self):

        base_dir = Path(__file__).resolve().parent.parent

        embeddings_path = base_dir / "data" / "embeddings.npy"
        metadata_path = base_dir / "data" / "embedding_metadata.json"

        if not embeddings_path.exists():
            raise FileNotFoundError(
                "Embeddings not found. Run python -m app.embeddings first."
            )

        if not metadata_path.exists():
            raise FileNotFoundError(
                "Embedding metadata not found. Run python -m app.embeddings first."
            )

        self.embeddings = np.load(embeddings_path)

        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        if isinstance(self.metadata, dict):
            stored_model = self.metadata.get("model")

            if stored_model and stored_model != MODEL_NAME:
                raise ValueError(
                    f"Embedding model mismatch: {stored_model}"
                )

            self.metadata = self.metadata.get("functions", [])

        if len(self.embeddings) != len(self.metadata):
            raise ValueError(
                "Embeddings and metadata size do not match."
            )

        self.model = SentenceTransformer(MODEL_NAME)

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

        languages = {
            item.get("language", "unknown")
            for item in self.metadata
        }

        print("Supported indexed languages:", sorted(languages))

    # =================================================
    # 1. NORMALIZE FUNCTION NAMES
    # =================================================

    @staticmethod
    def normalize_name(name):

        return str(name).split("::")[-1].strip().lower()

    # =================================================
    # 2. EXACT FUNCTION NAME SEARCH
    # =================================================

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

    # =================================================
    # 3. DETECT FUNCTION NAME IN QUERY
    # =================================================

    def detect_function_name(self, query):

        query_lower = query.lower()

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

    # =================================================
    # 4. EXPAND QUERY USING DICTIONARY
    # =================================================

    @staticmethod
    def expand_query(query):

        query_lower = query.lower()

        expanded_terms = []

        for concept, related_terms in QUERY_DICTIONARY.items():

            if concept in query_lower:

                expanded_terms.extend(related_terms)

        if expanded_terms:
            return query + " " + " ".join(expanded_terms)

        return query

    # =================================================
    # 5. LANGUAGE FILTER
    # =================================================

    @staticmethod
    def filter_by_language(results, language=None):

        if not language:
            return results

        language = language.lower().strip()

        return [
            item for item in results
            if item.get("language", "").lower() == language
        ]

    # =================================================
    # 6. SEMANTIC SEARCH
    # =================================================

    def semantic_search(
        self,
        query,
        top_k=5,
        min_score=0.15,
        language=None
    ):

        expanded_query = self.expand_query(query)

        query_embedding = self.model.encode(
            expanded_query,
            normalize_embeddings=True
        )

        similarities = np.dot(
            self.embeddings,
            query_embedding
        )

        top_indices = np.argsort(similarities)[::-1]

        results = []

        for index in top_indices:

            score = float(similarities[index])

            if score < min_score:
                break

            result = dict(self.metadata[index])

            result["similarity"] = score
            result["retrieval_type"] = "semantic"

            results.append(result)

        results = self.filter_by_language(
            results,
            language
        )

        return results[:top_k]

    # =================================================
    # 7. MAIN SEARCH
    # =================================================

    def search(
        self,
        query,
        top_k=5,
        min_score=0.15,
        language=None
    ):

        if not query or not query.strip():
            return []

        if language:
            language = language.lower().strip()

        function_name = self.detect_function_name(query)

        if function_name:

            exact_results = self.search_by_function_name(
                function_name
            )

            exact_results = self.filter_by_language(
                exact_results,
                language
            )

            if exact_results:
                return exact_results[:top_k]

        return self.semantic_search(
            query,
            top_k=top_k,
            min_score=min_score,
            language=language
        )

    # =================================================
    # 8. SEARCH WITH CALL GRAPH
    # =================================================

    def search_with_graph(
        self,
        query,
        top_k=5,
        depth=1,
        min_score=0.15,
        language=None
    ):

        results = self.search(
            query,
            top_k=top_k,
            min_score=min_score,
            language=language
        )

        if not results:
            return []

        return expand_results(
            results,
            self.metadata,
            depth=depth
        )
