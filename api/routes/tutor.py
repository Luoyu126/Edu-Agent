"""Session and tutoring routes."""

from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from api.schemas import (
    EndSessionResponse,
    SessionLogsResponse,
    SessionStateResponse,
    StartSessionRequest,
    StartSessionResponse,
    TurnRequest,
    TurnResponse,
)
from api.session_manager import SessionManager

router = APIRouter(prefix="/api/session", tags=["session"])


def _manager(request: Request) -> SessionManager:
    return request.app.state.session_manager


@router.post("/start", response_model=StartSessionResponse)
def start_session(payload: StartSessionRequest, request: Request) -> StartSessionResponse:
    manager = _manager(request)
    return StartSessionResponse(**manager.start_session(payload))


@router.post("/{session_id}/turn", response_model=TurnResponse)
def run_turn(session_id: str, payload: TurnRequest, request: Request) -> TurnResponse:
    manager = _manager(request)
    try:
        result = manager.run_turn(session_id=session_id, request=payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return TurnResponse(**result)


@router.post("/{session_id}/turn/stream")
def run_turn_stream(session_id: str, payload: TurnRequest, request: Request) -> StreamingResponse:
    manager = _manager(request)

    def _event_stream():
        try:
            for event in manager.stream_turn_events(session_id=session_id, request=payload):
                event_name = event.get("event", "message")
                data = json.dumps(event.get("data", {}), ensure_ascii=False)
                yield f"event: {event_name}\ndata: {data}\n\n"
        except KeyError as exc:
            data = json.dumps({"detail": str(exc)}, ensure_ascii=False)
            yield f"event: error\ndata: {data}\n\n"

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/{session_id}/state", response_model=SessionStateResponse)
def get_session_state(session_id: str, request: Request) -> SessionStateResponse:
    manager = _manager(request)
    try:
        result = manager.get_state(session_id=session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return SessionStateResponse(**result)


@router.get("/{session_id}/log", response_model=SessionLogsResponse)
def get_session_log(session_id: str, request: Request) -> SessionLogsResponse:
    manager = _manager(request)
    return SessionLogsResponse(**manager.get_logs(session_id=session_id))


@router.post("/{session_id}/end", response_model=EndSessionResponse)
def end_session(session_id: str, request: Request) -> EndSessionResponse:
    manager = _manager(request)
    try:
        result = manager.end_session(session_id=session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return EndSessionResponse(**result)
