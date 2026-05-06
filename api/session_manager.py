"""In-memory session manager for web API."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from threading import Event, Lock, Thread
import time
from typing import Any, Callable
from uuid import uuid4

from api.schemas import StartSessionRequest, TurnRequest
from src.agents.supervisor import SupervisorAgent
from src.core.knowledge_graph import KnowledgeGraph
from src.core.state import ChronosState, advance_time, create_initial_state
from src.utils.logger import append_session_event, read_session_events, write_session_summary


@dataclass
class SessionRuntime:
    """Runtime wrapper for session state and timer metadata."""

    state: ChronosState
    timer_active: bool
    last_tick_seconds: float


@dataclass
class SessionManager:
    """Keep active sessions and bridge API requests to core orchestration."""

    supervisor: SupervisorAgent = field(default_factory=SupervisorAgent)
    knowledge_graph: KnowledgeGraph = field(default_factory=KnowledgeGraph)
    time_fn: Callable[[], float] = time.monotonic
    enable_background_timer: bool = True
    tick_interval_seconds: float = 1.0
    _sessions: dict[str, SessionRuntime] = field(default_factory=dict)
    _lock: Lock = field(default_factory=Lock)
    _stop_event: Event = field(default_factory=Event, init=False)
    _timer_thread: Thread | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if not self.enable_background_timer:
            return
        self._timer_thread = Thread(target=self._timer_loop, name="session-timer", daemon=True)
        self._timer_thread.start()

    def start_session(self, request: StartSessionRequest) -> dict[str, Any]:
        """Create a new session with initial tutor kickoff."""
        session_id = uuid4().hex
        learning_path = request.learning_path or self._default_learning_path(request.target_concept)

        state = create_initial_state(
            target_concept=request.target_concept,
            learning_path=learning_path,
            mastery_score=request.initial_mastery,
            total_time=request.total_time,
        )
        kickoff = self.supervisor.run(state=state, user_response="", turn_seconds=0)
        updated_state = kickoff["state"]
        now = self.time_fn()

        with self._lock:
            self._sessions[session_id] = SessionRuntime(
                state=updated_state,
                timer_active=True,
                last_tick_seconds=now,
            )

        append_session_event(
            session_id=session_id,
            event={
                "turn_index": updated_state["script_index"],
                "mode": updated_state["pacing_mode"],
                "mode_reason": kickoff["mode_reason"],
                "current_concept": updated_state["current_concept"],
                "user_input": "",
                "tutor_response": kickoff["tutor_response"],
                "evaluation_strategy": kickoff["evaluation_strategy"],
                "global_mastery": updated_state["global_mastery"],
                "remaining_time": updated_state["remaining_time"],
            },
        )

        return {
            "session_id": session_id,
            "state": updated_state,
            "tutor_response": kickoff["tutor_response"],
            "mode_reason": kickoff["mode_reason"],
        }

    def run_turn(self, session_id: str, request: TurnRequest) -> dict[str, Any]:
        """Run one tutoring turn for an active session."""
        with self._lock:
            runtime = self._get_runtime_locked(session_id)
            self._tick_runtime_locked(runtime)
            state = dict(runtime.state)
            previous_mastery = dict(state["mastery_score"])
            previous_global = state["global_mastery"]
            previous_concept = state["current_concept"]
            snapshot_elapsed = state["elapsed_time"]

        result = self.supervisor.run(
            state=state,
            user_response=request.user_response,
            question_type=request.question_type,
            is_correct=request.is_correct,
            turn_seconds=request.turn_seconds or 0,
        )
        updated_state = result["state"]
        now = self.time_fn()

        with self._lock:
            runtime = self._get_runtime_locked(session_id)
            self._tick_runtime_locked(runtime, now_seconds=now)

            additional_elapsed = runtime.state["elapsed_time"] - snapshot_elapsed
            if additional_elapsed > 0:
                updated_state = advance_time(updated_state, additional_elapsed)

            runtime.state = updated_state
            if request.user_response.strip():
                # Start background timer after the first user response.
                runtime.timer_active = True
            runtime.last_tick_seconds = now

        append_session_event(
            session_id=session_id,
            event={
                "turn_index": updated_state["script_index"],
                "mode": updated_state["pacing_mode"],
                "mode_reason": result["mode_reason"],
                "concept_before": previous_concept,
                "current_concept": updated_state["current_concept"],
                "user_input": request.user_response,
                "question_type": request.question_type,
                "tutor_response": result["tutor_response"],
                "evaluation_strategy": result["evaluation_strategy"],
                "mastery_before": previous_mastery,
                "mastery_after": updated_state["mastery_score"],
                "global_mastery_before": previous_global,
                "global_mastery_after": updated_state["global_mastery"],
                "remaining_time": updated_state["remaining_time"],
            },
        )

        return {
            "session_id": session_id,
            "state": updated_state,
            "tutor_response": result["tutor_response"],
            "mode_reason": result["mode_reason"],
            "evaluation_strategy": result["evaluation_strategy"],
        }

    def get_state(self, session_id: str) -> dict[str, Any]:
        """Return session state."""
        with self._lock:
            runtime = self._get_runtime_locked(session_id)
            self._tick_runtime_locked(runtime)
            state = dict(runtime.state)
        return {
            "session_id": session_id,
            "state": state,
        }

    def stream_turn_events(self, session_id: str, request: TurnRequest) -> Iterator[dict[str, Any]]:
        """Stream turn processing events and final response payload."""
        yield {"event": "status", "data": {"phase": "preparing"}}

        with self._lock:
            runtime = self._get_runtime_locked(session_id)
            self._tick_runtime_locked(runtime)
            state = dict(runtime.state)
            previous_mastery = dict(state["mastery_score"])
            previous_global = state["global_mastery"]
            previous_concept = state["current_concept"]
            snapshot_elapsed = state["elapsed_time"]

        prepared, tutor_stream = self.supervisor.run_stream(
            state=state,
            user_response=request.user_response,
            question_type=request.question_type,
            is_correct=request.is_correct,
            turn_seconds=request.turn_seconds or 0,
        )

        yield {"event": "status", "data": {"phase": "tutoring"}}

        chunks: list[str] = []
        for chunk in tutor_stream:
            if not chunk:
                continue
            chunks.append(chunk)
            yield {"event": "chunk", "data": {"text": chunk}}

        tutor_response = "".join(chunks).strip()
        if not tutor_response:
            tutor_response = self.supervisor.tutor.respond(prepared["state"])
            yield {"event": "chunk", "data": {"text": tutor_response}}

        updated_state = self.supervisor.finalize_turn(prepared["state"], tutor_response)
        now = self.time_fn()

        with self._lock:
            runtime = self._get_runtime_locked(session_id)
            self._tick_runtime_locked(runtime, now_seconds=now)

            additional_elapsed = runtime.state["elapsed_time"] - snapshot_elapsed
            if additional_elapsed > 0:
                updated_state = advance_time(updated_state, additional_elapsed)

            runtime.state = updated_state
            if request.user_response.strip():
                runtime.timer_active = True
            runtime.last_tick_seconds = now

        append_session_event(
            session_id=session_id,
            event={
                "turn_index": updated_state["script_index"],
                "mode": updated_state["pacing_mode"],
                "mode_reason": prepared["mode_reason"],
                "concept_before": previous_concept,
                "current_concept": updated_state["current_concept"],
                "user_input": request.user_response,
                "question_type": request.question_type,
                "tutor_response": tutor_response,
                "evaluation_strategy": prepared["evaluation_strategy"],
                "mastery_before": previous_mastery,
                "mastery_after": updated_state["mastery_score"],
                "global_mastery_before": previous_global,
                "global_mastery_after": updated_state["global_mastery"],
                "remaining_time": updated_state["remaining_time"],
            },
        )

        final_payload = {
            "session_id": session_id,
            "state": updated_state,
            "tutor_response": tutor_response,
            "mode_reason": prepared["mode_reason"],
            "evaluation_strategy": prepared["evaluation_strategy"],
        }
        yield {"event": "final", "data": final_payload}

    def get_logs(self, session_id: str) -> dict[str, Any]:
        """Return session event stream."""
        return {
            "session_id": session_id,
            "events": read_session_events(session_id),
        }

    def end_session(self, session_id: str) -> dict[str, Any]:
        """Finalize a session and persist summary."""
        with self._lock:
            runtime = self._get_runtime_locked(session_id)
            self._tick_runtime_locked(runtime)
            state = dict(runtime.state)
        events = read_session_events(session_id)
        mode_counts = Counter(event.get("mode", "unknown") for event in events)

        summary = {
            "target_concept": state["target_concept"],
            "final_global_mastery": state["global_mastery"],
            "total_turns": state["script_index"],
            "remaining_time": state["remaining_time"],
            "mode_counts": dict(mode_counts),
            "final_mastery_scores": state["mastery_score"],
        }
        write_session_summary(session_id, summary)

        with self._lock:
            self._sessions.pop(session_id, None)

        return {
            "session_id": session_id,
            "summary": summary,
        }

    def _default_learning_path(self, target_concept: str) -> list[str]:
        path = self.knowledge_graph.get_prerequisite_chain(target_concept)
        if target_concept not in path:
            path.append(target_concept)
        return path or [target_concept]

    def _timer_loop(self) -> None:
        while not self._stop_event.wait(self.tick_interval_seconds):
            now = self.time_fn()
            with self._lock:
                for runtime in self._sessions.values():
                    self._tick_runtime_locked(runtime, now_seconds=now)

    def shutdown(self) -> None:
        """Stop background timer thread (mainly used in tests)."""
        self._stop_event.set()
        if self._timer_thread and self._timer_thread.is_alive():
            self._timer_thread.join(timeout=1)

    def _get_runtime_locked(self, session_id: str) -> SessionRuntime:
        if session_id not in self._sessions:
            raise KeyError(f"Session not found: {session_id}")
        return self._sessions[session_id]

    def _tick_runtime_locked(self, runtime: SessionRuntime, now_seconds: float | None = None) -> None:
        now = self.time_fn() if now_seconds is None else now_seconds
        if not runtime.timer_active:
            runtime.last_tick_seconds = now
            return

        delta_seconds = int(now - runtime.last_tick_seconds)
        if delta_seconds <= 0:
            return

        runtime.state = advance_time(runtime.state, delta_seconds)
        runtime.last_tick_seconds += delta_seconds
