"""Neural/vector-space retrieval module over domain documents."""

import json
from pathlib import Path
from typing import Dict, List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class NeuralEvidenceRetriever:
    """Retrieves top-k supporting passages using TF-IDF cosine similarity (swappable with embeddings)."""

    def __init__(self, corpus_path: str) -> None:
        data = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
        self.docs: List[Dict[str, str]] = data
        texts = [f"{d['title']} {d['topic']} {d['text']}" for d in self.docs]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.doc_matrix = self.vectorizer.fit_transform(texts)

    def retrieve(self, query: str, top_k: int = 2) -> List[Dict[str, object]]:
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.doc_matrix).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]
        results: List[Dict[str, object]] = []
        for idx in top_indices:
            doc = dict(self.docs[int(idx)])
            doc["score"] = float(scores[int(idx)])
            results.append(doc)
        return results