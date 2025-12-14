"""Unified API for writing and querying long-term memory."""
from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import List

from memory.schemas_task1 import EventClip, LongTermMemory, WorkingMemoryEntry
from memory.vector_store import VectorStore
from memory.graph_store import GraphStore


class MemoryService:
    def __init__(self, storage_path: str | Path | None = None) -> None:
        self.vector_store = VectorStore()
        self.graph_store = GraphStore()
        self.working_memory: List[WorkingMemoryEntry] = []
        self.storage_path = Path(storage_path) if storage_path else None
        self._load_persisted_entries()

    def _embed(self, text: str) -> List[float]:
        random.seed(hash(text) % 2 ** 32)
        return [random.random() for _ in range(8)]

    def memory_upsert(self, memory: LongTermMemory) -> None:
        self.vector_store.upsert(memory.entity_id, memory.vector_embedding, memory.attributes)
        self.graph_store.upsert_entity(memory.entity_id, memory.attributes)
        for relation, targets in memory.relations.items():
            for target in targets:
                self.graph_store.upsert_relation(memory.entity_id, relation, target)

    def append_working_memory(self, entry: WorkingMemoryEntry) -> None:
        self._register_entry(entry, persist=True)

    def ingest_event_memory(self, event: EventClip, entry: WorkingMemoryEntry) -> None:
        embedding = self._embed(entry.summary)
        memory = LongTermMemory(
            entity_id=entry.entry_id,
            entity_type="event_summary",
            attributes={
                "summary": entry.summary,
                "robot_action": entry.robot_action,
                "event_ref": event.clip_id,
                "analysis": entry.analysis or "",
            },
            relations={"follows": [entry.event_ref]},
            vector_embedding=embedding,
            evidence_refs=entry.evidence_paths or [cf.frame_id for cf in event.compressed_tokens],
        )
        self.memory_upsert(memory)

    def update_entry_analysis(self, entry: WorkingMemoryEntry) -> None:
        if not entry.analysis:
            return
        embedding = self._embed(entry.summary)
        self.vector_store.upsert(entry.entry_id, embedding, self._vector_payload(entry))
        self.graph_store.upsert_entity(entry.entry_id, {"analysis": entry.analysis})
        self._flush_to_disk()

    def retrieve_by_text(self, query: str, top_k: int = 3) -> List[WorkingMemoryEntry]:
        embedding = self._embed(query)
        results = self.vector_store.similarity_search(embedding, top_k)
        entries = []
        for _, payload in results:
            summary = payload.get("summary") or str(payload)
            entries.append(
                WorkingMemoryEntry(
                    entry_id=payload.get("entry_id", "vector"),
                    sequence_id=payload.get("sequence_id", 0),
                    event_ref=payload.get("event_ref", "unknown"),
                    summary=summary,
                    tool_calls=[],
                    robot_action="",
                    priority=0.0,
                    evidence_paths=payload.get("evidence_paths", []),
                    analysis=payload.get("analysis"),
                    metadata=payload.get("metadata", {}),
                )
            )
        return entries

    def _vector_payload(self, entry: WorkingMemoryEntry) -> dict:
        payload = {
            "entry_id": entry.entry_id,
            "sequence_id": entry.sequence_id,
            "summary": entry.summary,
            "event_ref": entry.event_ref,
            "evidence_paths": entry.evidence_paths,
            "metadata": entry.metadata,
        }
        if entry.analysis:
            payload["analysis"] = entry.analysis
        return payload

    def _register_entry(self, entry: WorkingMemoryEntry, persist: bool) -> None:
        self.working_memory.append(entry)
        embedding = self._embed(entry.summary)
        self.vector_store.upsert(entry.entry_id, embedding, self._vector_payload(entry))
        if persist:
            self._flush_to_disk()

    def _flush_to_disk(self) -> None:
        if not self.storage_path:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = [self._serialize_entry(entry) for entry in self.working_memory]
        with self.storage_path.open("w", encoding="utf-8") as f:
            json.dump(serialized, f, ensure_ascii=False, indent=2)

    def _load_persisted_entries(self) -> None:
        if not self.storage_path or not self.storage_path.exists():
            return
        with self.storage_path.open("r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                return
        for raw in data:
            entry = self._deserialize_entry(raw)
            self._register_entry(entry, persist=False)

    def _serialize_entry(self, entry: WorkingMemoryEntry) -> dict:
        return {
            "entry_id": entry.entry_id,
            "sequence_id": entry.sequence_id,
            "event_ref": entry.event_ref,
            "summary": entry.summary,
            "tool_calls": entry.tool_calls,
            "robot_action": entry.robot_action,
            "priority": entry.priority,
            "created_at": entry.created_at.isoformat(),
            "evidence_paths": entry.evidence_paths,
            "analysis": entry.analysis,
            "metadata": entry.metadata,
        }

    def _deserialize_entry(self, raw: dict) -> WorkingMemoryEntry:
        return WorkingMemoryEntry(
            entry_id=raw["entry_id"],
            sequence_id=raw.get("sequence_id", 0),
            event_ref=raw["event_ref"],
            summary=raw["summary"],
            tool_calls=raw.get("tool_calls", []),
            robot_action=raw.get("robot_action", ""),
            priority=raw.get("priority", 0.0),
            created_at=datetime.fromisoformat(raw["created_at"])
            if "created_at" in raw
            else datetime.utcnow(),
            evidence_paths=raw.get("evidence_paths", []),
            analysis=raw.get("analysis"),
            metadata=raw.get("metadata", {}),
        )
