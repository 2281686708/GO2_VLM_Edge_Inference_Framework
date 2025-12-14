"""Simple adjacency-based knowledge graph."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class Relation:
    source: str
    relation: str
    target: str


class GraphStore:
    def __init__(self) -> None:
        self.nodes: Dict[str, Dict[str, str]] = {}
        self.edges: Dict[str, List[Relation]] = defaultdict(list)

    def upsert_entity(self, entity_id: str, attributes: Dict[str, str]) -> None:
        self.nodes.setdefault(entity_id, {}).update(attributes)

    def upsert_relation(self, source: str, relation: str, target: str) -> None:
        self.edges[source].append(Relation(source, relation, target))

    def query_neighbors(self, entity_id: str) -> List[Relation]:
        return list(self.edges.get(entity_id, []))
