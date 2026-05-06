"""Tutor agent implementing pacing-aware Socratic responses."""

from __future__ import annotations

from collections.abc import Iterator

from config.prompts import render_tutor_prompt
from src.core.knowledge_graph import KnowledgeGraph
from src.core.state import ChronosState
from src.utils.llm_client import LLMClient


class TutorAgent:
    """Generate tutor prompts with strategy-specific tone and focus."""

    def __init__(self, knowledge_graph: KnowledgeGraph | None = None, llm_client: LLMClient | None = None) -> None:
        self.knowledge_graph = knowledge_graph or KnowledgeGraph()
        self.llm_client = llm_client or LLMClient()

    def respond(self, state: ChronosState) -> str:
        """Produce a tutor message from current mode and concept."""
        return "".join(self.respond_stream(state))

    def respond_stream(self, state: ChronosState) -> Iterator[str]:
        """Produce tutor message as a stream of chunks."""
        mode = state["pacing_mode"]
        concept = state["current_concept"]
        core_idea = self.knowledge_graph.get_core_idea(concept)
        prerequisites = self.knowledge_graph.get_prerequisites(concept)
        prerequisite = prerequisites[0] if prerequisites else "基础概念"

        rendered_prompt = render_tutor_prompt(
            mode=mode,
            concept=concept,
            core_idea=core_idea,
            prerequisite=prerequisite,
        )

        llm_stream = self.llm_client.chat_stream(
            messages=[
                {"role": "system", "content": rendered_prompt},
                {
                    "role": "user",
                    "content": (
                        f"学习目标: {state['target_concept']}\n"
                        f"学习路径: {state['learning_path']}\n"
                        "请给出这一轮对用户的教学提问/引导（2-4句，中文）。"
                    ),
                },
            ],
            temperature=0.6,
            max_tokens=380,
        )
        if llm_stream is not None:
            emitted = False
            for chunk in llm_stream:
                emitted = True
                yield chunk
            if emitted:
                return

        yield self._fallback_response(state=state, concept=concept, core_idea=core_idea, prerequisite=prerequisite)

    def _fallback_response(self, state: ChronosState, concept: str, core_idea: str, prerequisite: str) -> str:
        """Rule-based fallback when LLM is unavailable."""
        mode = state["pacing_mode"]
        if mode == "accelerated":
            return (
                f"加速模式：先抓核心直觉——{core_idea}。"
                f"你能用一句话说明 `{concept}` 为什么有助于理解 `{state['target_concept']}` 吗？"
            )

        if mode == "remedial":
            return (
                f"补救模式：先回到 `{prerequisite}`。"
                f"试着解释它和 `{concept}` 的关系，再说说你最不确定的地方。"
            )

        if mode == "wrap_up":
            return (
                f"总结模式：请你把 `{state['learning_path']}` 串成一条因果链，"
                f"最后说明 `{state['target_concept']}` 的几何意义是什么。"
            )

        return (
            f"正常模式：围绕 `{concept}` 思考这个问题——{core_idea}"
            "。你愿意先给出你的直觉，再一起推敲吗？"
        )
