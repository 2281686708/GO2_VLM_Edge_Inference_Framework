"""Interfaces with the memory service for contextual lookup."""
from __future__ import annotations

from typing import List

from memory.memory_service_task1 import MemoryService


class RetrievalTool:
    name = "retrieve"

    def __init__(self, memory_service: MemoryService) -> None:
        self.memory_service = memory_service

    def __call__(self, query: str) -> List[str]:
        results = self.memory_service.retrieve_by_text(query, top_k=3)
        return [r.summary for r in results]
