export type QuestionType = "objective" | "open_ended" | "hybrid";

export interface ChronosState {
  total_time: number;
  remaining_time: number;
  elapsed_time: number;
  target_concept: string;
  current_concept: string;
  mastery_score: Record<string, number>;
  global_mastery: number;
  pacing_mode: "normal" | "accelerated" | "remedial" | "wrap_up";
  learning_path: string[];
  dialogue_history: Array<{ role: string; content: string }>;
  script_index: number;
}

export interface StartSessionResponse {
  session_id: string;
  state: ChronosState;
  tutor_response: string;
  mode_reason: string;
}

export interface TurnResponse {
  session_id: string;
  state: ChronosState;
  tutor_response: string;
  mode_reason: string;
  evaluation_strategy: string | null;
}

export interface SessionStateResponse {
  session_id: string;
  state: ChronosState;
}

export interface SessionLogEvent {
  timestamp: string;
  session_id: string;
  turn_index: number;
  mode: string;
  mode_reason: string;
  user_input: string;
  tutor_response: string;
  evaluation_strategy: string | null;
  global_mastery?: number;
  global_mastery_before?: number;
  global_mastery_after?: number;
  remaining_time: number;
  current_concept?: string;
}
