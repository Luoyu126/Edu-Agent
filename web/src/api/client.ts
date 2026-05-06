import type {
  QuestionType,
  SessionLogEvent,
  SessionStateResponse,
  StartSessionResponse,
  TurnResponse
} from "../types";

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `Request failed: ${response.status}`);
  }

  return (await response.json()) as T;
}

export async function startSession(targetConcept = "导数的几何意义"): Promise<StartSessionResponse> {
  return request<StartSessionResponse>("/api/session/start", {
    method: "POST",
    body: JSON.stringify({ target_concept: targetConcept })
  });
}

export async function sendTurn(
  sessionId: string,
  userResponse: string,
  questionType: QuestionType
): Promise<TurnResponse> {
  return request<TurnResponse>(`/api/session/${sessionId}/turn`, {
    method: "POST",
    body: JSON.stringify({
      user_response: userResponse,
      question_type: questionType
    })
  });
}

function parseSseEvent(block: string): { event: string; data: string } | null {
  const lines = block
    .split("\n")
    .map((line) => line.trimEnd())
    .filter(Boolean);
  if (!lines.length) {
    return null;
  }

  let event = "message";
  const dataLines: string[] = [];
  for (const line of lines) {
    if (line.startsWith("event:")) {
      event = line.slice(6).trim();
      continue;
    }
    if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trim());
    }
  }
  return { event, data: dataLines.join("\n") };
}

function splitSseBlocks(buffer: string): { blocks: string[]; rest: string } {
  const blocks: string[] = [];
  let rest = buffer;

  while (true) {
    const boundary = rest.search(/\r?\n\r?\n/);
    if (boundary === -1) {
      break;
    }
    const match = rest.slice(boundary).match(/^\r?\n\r?\n/);
    const boundaryLen = match ? match[0].length : 2;
    const block = rest.slice(0, boundary);
    blocks.push(block);
    rest = rest.slice(boundary + boundaryLen);
  }

  return { blocks, rest };
}

export async function sendTurnStream(
  sessionId: string,
  userResponse: string,
  questionType: QuestionType,
  onChunk: (text: string) => void
): Promise<TurnResponse> {
  const response = await fetch(`/api/session/${sessionId}/turn/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      user_response: userResponse,
      question_type: questionType
    })
  });

  if (!response.ok || !response.body) {
    const text = await response.text();
    throw new Error(text || `Request failed: ${response.status}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalPayload: TurnResponse | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }

    buffer += decoder.decode(value, { stream: true });
    const { blocks, rest } = splitSseBlocks(buffer);
    buffer = rest;
    for (const rawBlock of blocks) {
      const parsed = parseSseEvent(rawBlock);
      if (parsed) {
        if (parsed.event === "chunk") {
          const chunk = JSON.parse(parsed.data) as { text?: string };
          if (chunk.text) {
            onChunk(chunk.text);
          }
        } else if (parsed.event === "final") {
          finalPayload = JSON.parse(parsed.data) as TurnResponse;
        } else if (parsed.event === "error") {
          const err = JSON.parse(parsed.data) as { detail?: string };
          throw new Error(err.detail || "Streaming request failed");
        }
      }
    }
  }

  // Best-effort parse for trailing buffered event block.
  if (buffer.trim()) {
    const parsed = parseSseEvent(buffer.trim());
    if (parsed?.event === "final") {
      finalPayload = JSON.parse(parsed.data) as TurnResponse;
    }
  }

  if (!finalPayload) {
    throw new Error("Stream ended without final payload");
  }
  return finalPayload;
}

export async function fetchLogs(sessionId: string): Promise<SessionLogEvent[]> {
  const data = await request<{ session_id: string; events: SessionLogEvent[] }>(
    `/api/session/${sessionId}/log`
  );
  return data.events;
}

export async function fetchSessionState(sessionId: string): Promise<SessionStateResponse> {
  return request<SessionStateResponse>(`/api/session/${sessionId}/state`);
}

export async function endSession(sessionId: string): Promise<void> {
  await request(`/api/session/${sessionId}/end`, { method: "POST" });
}
