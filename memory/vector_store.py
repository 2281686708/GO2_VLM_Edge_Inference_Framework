"""Tiny in-memory vector store with cosine similarity."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np


@dataclass
class VectorRecord:
    key: str
    embedding: np.ndarray
    payload: dict


class VectorStore:
    def __init__(self) -> None:
        self._records: List[VectorRecord] = []

    def upsert(self, key: str, embedding: Sequence[float], payload: dict) -> None:
        vec = np.array(embedding, dtype=np.float32)
        for record in self._records:
            if record.key == key:
                record.embedding = vec
                record.payload = payload
                return
        self._records.append(VectorRecord(key=key, embedding=vec, payload=payload))

    def similarity_search(self, embedding: Sequence[float], top_k: int = 3) -> List[Tuple[float, dict]]:
        if not self._records:
            return []
        query = np.array(embedding, dtype=np.float32)
        query = query / (np.linalg.norm(query) + 1e-8)
        scores = []
        for record in self._records:
            vec = record.embedding
            vec = vec / (np.linalg.norm(vec) + 1e-8)
            score = float(np.dot(query, vec))
            scores.append((score, record.payload))
        scores.sort(key=lambda item: item[0], reverse=True)
        return scores[:top_k]
