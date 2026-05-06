"""Planner agent for dynamic learning-path adjustments."""

from __future__ import annotations

import json
from typing import List

from src.core.knowledge_graph import KnowledgeGraph
from src.core.rhythm_controller import compress_path
from src.core.state import ChronosState
from src.utils.llm_client import LLMClient


class PlannerAgent:
    """Plan and adapt concept sequence based on mastery and pacing mode."""

    def __init__(
        self,
        knowledge_graph: KnowledgeGraph | None = None,
        accelerate_keep_ratio: float = 0.65,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.knowledge_graph = knowledge_graph or KnowledgeGraph()
        self.accelerate_keep_ratio = accelerate_keep_ratio
        self.llm_client = llm_client or LLMClient()

    def plan(self, state: ChronosState) -> List[str]:
        """Generate next learning path from current state."""
        current = state["current_concept"] or state["target_concept"]
        planned_path = self.knowledge_graph.plan_path(
            start=current,
            target=state["target_concept"],
            mastery=state["mastery_score"],
        )

        mode = state["pacing_mode"]
        if mode == "accelerated":
            planned_path = compress_path(
                path=planned_path,
                target=state["target_concept"],
                threshold=self.accelerate_keep_ratio,
            )
        elif mode == "remedial":
            planned_path = self._prepend_remedial_prerequisites(planned_path, state)

        if state["target_concept"] not in planned_path:
            planned_path.append(state["target_concept"])

        planned_path = self._unique_preserve_order(planned_path)
        llm_path = self._llm_refine_path(state, planned_path)
        if llm_path:
            return llm_path
        return planned_path

    def _prepend_remedial_prerequisites(self, path: List[str], state: ChronosState) -> List[str]:
        chain = self.knowledge_graph.get_prerequisite_chain(state["current_concept"])
        unmet = [
            concept
            for concept in chain
            if state["mastery_score"].get(concept, 0.0) < self.knowledge_graph.mastered_threshold
        ]
        return [*unmet, *path]

    def _llm_refine_path(self, state: ChronosState, baseline_path: List[str]) -> List[str] | None:
        """Use LLM to refine concept order, with strict validation."""
        if not self.llm_client.enabled:
            return None

        prompt = (
            "你是学习路径规划器。基于给定路径，输出更合理的教学顺序。\n"
            "要求：\n"
            "1) 只使用给定候选概念，不要新增概念。\n"
            "2) 必须包含目标概念。\n"
            "3) 输出 JSON: {\"path\": [\"概念1\", \"概念2\", ...]}，不要额外解释。\n\n"
            f"当前模式: {state['pacing_mode']}\n"
            f"目标概念: {state['target_concept']}\n"
            f"当前概念: {state['current_concept']}\n"
            f"掌握度: {json.dumps(state['mastery_score'], ensure_ascii=False)}\n"
            f"候选路径: {json.dumps(baseline_path, ensure_ascii=False)}"
        )
        response = self.llm_client.chat(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=300,
        )
        candidate = self.llm_client.parse_path_json(response)
        if not candidate:
            return None

        allowed = set(baseline_path)
        filtered = [concept for concept in candidate if concept in allowed]
        if not filtered:
            return None
        if state["target_concept"] not in filtered:
            filtered.append(state["target_concept"])
        return self._unique_preserve_order(filtered)

    @staticmethod
    def _unique_preserve_order(items: List[str]) -> List[str]:
        seen: set[str] = set()
        unique_items: List[str] = []
        for item in items:
            if item in seen:
                continue
            seen.add(item)
            unique_items.append(item)
        return unique_items
