from datetime import datetime
from pathlib import Path

from agent.realtime_agent import RealtimeAgent
from memory.memory_service import MemoryService
from memory.schemas import CompressedFrame, EventClip, Tracklet


def dummy_event(tmp_path: Path) -> EventClip:
    frame_path = tmp_path / "frame.jpg"
    frame_path.write_bytes(b"fake")
    compressed = CompressedFrame(
        frame_id="f0",
        timestamp=datetime.utcnow(),
        montage_path=frame_path,
        roi_metadata=[],
    )
    now = datetime.utcnow()
    return EventClip(
        clip_id="clip0",
        start_time=now,
        end_time=now,
        tracks=[Tracklet(track_id="t1", boxes=[(0, 0, 1, 1)])],
        keyframes=[frame_path],
        compressed_tokens=[compressed],
        event_type="motion",
    )


class DummyModel:
    def infer(self, prompt, images):
        return {"answer": f"mock summary for {prompt}", "plan": "call:robot"}


def test_realtime_agent_handles_event(tmp_path):
    event = dummy_event(tmp_path)
    agent = RealtimeAgent(MemoryService(), DummyModel())
    result = agent.handle_event(event)
    assert "summary" in result
    assert result["action"] in {"left", "right", "forward", "stop"}
