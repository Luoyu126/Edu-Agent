"""API tests for web session flow."""

import json

from fastapi.testclient import TestClient

from api.app import create_app
from api.session_manager import SessionManager
from src.agents.supervisor import SupervisorAgent


def test_session_api_lifecycle() -> None:
    """Start, run turn, inspect state/logs, then end session."""
    app = create_app(
        session_manager=SessionManager(
            supervisor=SupervisorAgent(mode=SupervisorAgent.MODE_RULE_BASED),
            enable_background_timer=False,
        )
    )
    with TestClient(app) as client:
        start = client.post("/api/session/start", json={"target_concept": "导数的几何意义"})
        assert start.status_code == 200
        start_data = start.json()
        session_id = start_data["session_id"]
        assert start_data["state"]["script_index"] == 1

        turn = client.post(
            f"/api/session/{session_id}/turn",
            json={
                "user_response": "导数是切线斜率的极限。",
                "question_type": "hybrid",
                "is_correct": True,
                "turn_seconds": 90,
            },
        )
        assert turn.status_code == 200
        turn_data = turn.json()
        assert turn_data["evaluation_strategy"] == "hybrid"
        assert turn_data["state"]["elapsed_time"] >= 90

        state = client.get(f"/api/session/{session_id}/state")
        assert state.status_code == 200
        assert state.json()["state"]["script_index"] == 2

        logs = client.get(f"/api/session/{session_id}/log")
        assert logs.status_code == 200
        assert len(logs.json()["events"]) >= 2

        end = client.post(f"/api/session/{session_id}/end")
        assert end.status_code == 200
        assert end.json()["summary"]["total_turns"] == 2


def test_stream_turn_endpoint_returns_chunks_and_final_payload() -> None:
    """Streaming endpoint should emit chunk events and final structured state."""
    app = create_app(
        session_manager=SessionManager(
            supervisor=SupervisorAgent(mode=SupervisorAgent.MODE_RULE_BASED),
            enable_background_timer=False,
        )
    )
    with TestClient(app) as client:
        start = client.post("/api/session/start", json={"target_concept": "导数的几何意义"})
        session_id = start.json()["session_id"]

        with client.stream(
            "POST",
            f"/api/session/{session_id}/turn/stream",
            json={
                "user_response": "导数和切线斜率相关。",
                "question_type": "open_ended",
            },
        ) as response:
            assert response.status_code == 200
            lines = [line for line in response.iter_lines() if line]

        final_payload = None
        has_chunk_event = False
        current_event = "message"
        for line in lines:
            if line.startswith("event:"):
                current_event = line.split(":", 1)[1].strip()
                continue
            if not line.startswith("data:"):
                continue
            data = json.loads(line.split(":", 1)[1].strip())
            if current_event == "chunk":
                has_chunk_event = True
            if current_event == "final":
                final_payload = data

        assert has_chunk_event
        assert final_payload is not None
        assert final_payload["session_id"] == session_id
        assert final_payload["state"]["script_index"] == 2
