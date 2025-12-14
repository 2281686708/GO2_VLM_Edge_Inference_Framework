from datetime import datetime
from pathlib import Path

from memory.memory_service import MemoryService
from memory.schemas import CompressedFrame, EventClip, WorkingMemoryEntry


def test_memory_retrieval_roundtrip():
    service = MemoryService()
    entry = WorkingMemoryEntry(
        entry_id="mem0",
        event_ref="clip0",
        summary="detected red bottle on the left",
        tool_calls=["detect"],
        robot_action="left",
        priority=0.9,
    )
    service.append_working_memory(entry)
    results = service.retrieve_by_text("red bottle")
    assert results
    assert "red bottle" in results[0].summary


def test_ingest_event_memory_creates_long_term_entry(tmp_path):
    service = MemoryService()
    frame_path = tmp_path / "f.jpg"
    frame_path.write_bytes(b"fake")
    event = EventClip(
        clip_id="clip1",
        start_time=datetime.utcnow(),
        end_time=datetime.utcnow(),
        tracks=[],
        keyframes=[frame_path],
        compressed_tokens=[
            CompressedFrame(
                frame_id="f0",
                timestamp=datetime.utcnow(),
                montage_path=frame_path,
                roi_metadata=[],
            )
        ],
    )
    entry = WorkingMemoryEntry(
        entry_id="mem1",
        event_ref=event.clip_id,
        summary="detected tree ahead",
        tool_calls=[],
        robot_action="forward",
        priority=0.5,
    )
    service.append_working_memory(entry)
    service.ingest_event_memory(event, entry)
    neighbors = service.graph_store.query_neighbors(entry.entry_id)
    assert neighbors


def test_update_entry_analysis_roundtrip():
    service = MemoryService()
    entry = WorkingMemoryEntry(
        entry_id="mem2",
        event_ref="clip2",
        summary="object detected",
        tool_calls=[],
        robot_action="stop",
        priority=0.1,
    )
    service.append_working_memory(entry)
    entry.analysis = "Detailed context for offline review."
    service.update_entry_analysis(entry)
    results = service.retrieve_by_text("object")
    assert results
    assert results[0].analysis == entry.analysis


def test_memory_persistence_roundtrip(tmp_path):
    store = tmp_path / "memory.json"
    service = MemoryService(storage_path=store)
    entry = WorkingMemoryEntry(
        entry_id="mem3",
        sequence_id=3,
        event_ref="clip3",
        summary="patrol start",
        tool_calls=[],
        robot_action="forward",
        priority=0.2,
        metadata={"motion_type": "patrol"},
    )
    service.append_working_memory(entry)
    assert store.exists()
    reloaded = MemoryService(storage_path=store)
    assert reloaded.working_memory
    assert reloaded.working_memory[0].summary == entry.summary
    assert reloaded.working_memory[0].metadata["motion_type"] == "patrol"
