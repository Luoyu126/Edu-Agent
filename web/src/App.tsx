import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { endSession, fetchLogs, fetchSessionState, sendTurnStream, startSession } from "./api/client";
import type { ChronosState, QuestionType, SessionLogEvent } from "./types";

function formatSeconds(seconds: number): string {
  const mm = String(Math.floor(seconds / 60)).padStart(2, "0");
  const ss = String(seconds % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

export default function App() {
  const [targetConcept, setTargetConcept] = useState("导数的几何意义");
  const [questionType, setQuestionType] = useState<QuestionType>("open_ended");
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [state, setState] = useState<ChronosState | null>(null);
  const [logs, setLogs] = useState<SessionLogEvent[]>([]);
  const [userInput, setUserInput] = useState("");
  const [pendingUserMessage, setPendingUserMessage] = useState<string | null>(null);
  const [streamingTutorText, setStreamingTutorText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const streamCharQueueRef = useRef<string[]>([]);
  const streamFlushTimerRef = useRef<number | null>(null);

  const masteryItems = useMemo(
    () =>
      state
        ? Object.entries(state.mastery_score).sort((a, b) => b[1] - a[1])
        : [],
    [state]
  );

  function enqueueStreamingText(text: string) {
    if (!text) {
      return;
    }
    streamCharQueueRef.current.push(...Array.from(text));
    if (streamFlushTimerRef.current !== null) {
      return;
    }

    streamFlushTimerRef.current = window.setInterval(() => {
      if (!streamCharQueueRef.current.length) {
        if (streamFlushTimerRef.current !== null) {
          window.clearInterval(streamFlushTimerRef.current);
          streamFlushTimerRef.current = null;
        }
        return;
      }

      const nextChunk = streamCharQueueRef.current.splice(0, 6).join("");
      setStreamingTutorText((prev) => prev + nextChunk);
    }, 16);
  }

  function flushStreamingQueueImmediately() {
    if (streamCharQueueRef.current.length) {
      const rest = streamCharQueueRef.current.join("");
      streamCharQueueRef.current = [];
      setStreamingTutorText((prev) => prev + rest);
    }
    if (streamFlushTimerRef.current !== null) {
      window.clearInterval(streamFlushTimerRef.current);
      streamFlushTimerRef.current = null;
    }
  }

  async function handleStart() {
    setBusy(true);
    setError(null);
    try {
      const result = await startSession(targetConcept);
      setSessionId(result.session_id);
      setState(result.state);
      setLogs(await fetchLogs(result.session_id));
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function handleSend(event: FormEvent) {
    event.preventDefault();
    if (!sessionId || !userInput.trim()) {
      return;
    }
    const outgoing = userInput.trim();
    setBusy(true);
    setError(null);
    setPendingUserMessage(outgoing);
    setStreamingTutorText("");
    streamCharQueueRef.current = [];
    setUserInput("");
    try {
      const result = await sendTurnStream(sessionId, outgoing, questionType, (chunk) => {
        enqueueStreamingText(chunk);
      });
      flushStreamingQueueImmediately();
      setState(result.state);
      setPendingUserMessage(null);
      setStreamingTutorText("");
      setLogs(await fetchLogs(sessionId));
    } catch (err) {
      setError((err as Error).message);
      flushStreamingQueueImmediately();
      setPendingUserMessage(null);
      setStreamingTutorText("");
    } finally {
      setBusy(false);
    }
  }

  async function handleEnd() {
    if (!sessionId) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await endSession(sessionId);
      setSessionId(null);
      setState(null);
      setUserInput("");
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const chatHistory = [...(state?.dialogue_history ?? [])];
  if (pendingUserMessage) {
    chatHistory.push({ role: "user", content: pendingUserMessage });
  }
  if (streamingTutorText) {
    chatHistory.push({ role: "assistant", content: streamingTutorText });
  }

  useEffect(() => {
    return () => {
      flushStreamingQueueImmediately();
    };
  }, []);

  useEffect(() => {
    if (!sessionId) {
      return;
    }

    let cancelled = false;
    const timerId = window.setInterval(async () => {
      try {
        const latest = await fetchSessionState(sessionId);
        if (!cancelled) {
          setState(latest.state);
        }
      } catch {
        // Ignore polling errors; interactive actions still surface failures.
      }
    }, 1000);

    return () => {
      cancelled = true;
      window.clearInterval(timerId);
    };
  }, [sessionId]);

  return (
    <div className="layout">
      <header className="topbar">
        <h1>ChronosTutor</h1>
        <div className="controls">
          <input
            value={targetConcept}
            onChange={(e) => setTargetConcept(e.target.value)}
            disabled={!!sessionId || busy}
            placeholder="目标概念"
          />
          <button onClick={handleStart} disabled={!!sessionId || busy}>
            开始会话
          </button>
          <button onClick={handleEnd} disabled={!sessionId || busy}>
            结束会话
          </button>
        </div>
      </header>

      {error ? <div className="error">{error}</div> : null}

      <main className="grid">
        <section className="panel chat">
          <h2>教学对话</h2>
          <div className="chat-list">
            {chatHistory.map((item, index) => (
              <div key={index} className={`bubble ${item.role}`}>
                <strong>{item.role === "assistant" ? "Tutor" : "You"}</strong>
                <p>{item.content}</p>
              </div>
            ))}
          </div>
          <form className="chat-form" onSubmit={handleSend}>
            <select
              value={questionType}
              onChange={(e) => setQuestionType(e.target.value as QuestionType)}
              disabled={!sessionId || busy}
            >
              <option value="open_ended">开放题（LLM评估）</option>
              <option value="objective">客观题（BKT评估）</option>
              <option value="hybrid">混合题（Hybrid评估）</option>
            </select>
            <textarea
              value={userInput}
              onChange={(e) => setUserInput(e.target.value)}
              disabled={!sessionId || busy}
              placeholder="输入你的回答..."
              rows={4}
            />
            <button type="submit" disabled={!sessionId || busy || !userInput.trim()}>
              发送
            </button>
          </form>
        </section>

        <section className="panel status">
          <h2>状态面板</h2>
          {state ? (
            <>
              <p>
                <strong>模式：</strong>
                {state.pacing_mode}
              </p>
              <p>
                <strong>当前概念：</strong>
                {state.current_concept}
              </p>
              <p>
                <strong>剩余时间：</strong>
                {formatSeconds(state.remaining_time)}
              </p>
              <p>
                <strong>全局掌握度：</strong>
                {(state.global_mastery * 100).toFixed(1)}%
              </p>
              <h3>学习路径</h3>
              <ol>
                {state.learning_path.map((concept) => (
                  <li key={concept}>{concept}</li>
                ))}
              </ol>
              <h3>概念掌握度</h3>
              <ul>
                {masteryItems.map(([concept, score]) => (
                  <li key={concept}>
                    {concept}: {(score * 100).toFixed(1)}%
                  </li>
                ))}
              </ul>
            </>
          ) : (
            <p>还未开始会话。</p>
          )}
        </section>

        <section className="panel logs">
          <h2>会话日志</h2>
          <div className="log-list">
            {logs.map((event) => (
              <div className="log-item" key={`${event.session_id}-${event.turn_index}-${event.timestamp}`}>
                <div>
                  <strong>Turn {event.turn_index}</strong> | {event.mode} |{" "}
                  {formatSeconds(event.remaining_time)}
                </div>
                <div>Strategy: {event.evaluation_strategy ?? "none"}</div>
                <div className="muted">{event.user_input || "(system kickoff)"}</div>
              </div>
            ))}
          </div>
        </section>
      </main>
    </div>
  );
}
