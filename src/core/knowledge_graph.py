"""JSON-backed knowledge graph manager for Phase 2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


class KnowledgeGraph:
    """Read concept graph data and provide planning utilities."""

    def __init__(self, data_dir: Path | None = None, mastered_threshold: float = 0.8) -> None:
        if data_dir is None:
            self.data_dir = Path(__file__).resolve().parents[2] / "data" / "knowledge_graph"
        else:
            self.data_dir = data_dir

        self.mastered_threshold = mastered_threshold
        self.concepts: Dict[str, Dict[str, Any]] = self._load_json("concepts.json")
        self.prerequisites: Dict[str, List[Dict[str, Any]]] = self._load_json("prerequisites.json")

    def get_prerequisites(self, concept: str) -> List[str]:
        """Return direct prerequisite concepts ordered by edge weight."""
        direct_edges = self.prerequisites.get(concept, [])
        ordered = sorted(direct_edges, key=lambda edge: edge.get("weight", 0.0), reverse=True)
        return [str(edge["concept"]) for edge in ordered]

    def get_difficulty(self, concept: str) -> float:
        """Return concept difficulty score."""
        if concept not in self.concepts:
            raise KeyError(f"Unknown concept: {concept}")
        return float(self.concepts[concept]["difficulty"])

    def get_core_idea(self, concept: str) -> str:
        """Return concise core intuition for a concept."""
        if concept not in self.concepts:
            raise KeyError(f"Unknown concept: {concept}")
        return str(self.concepts[concept]["core_idea"])

    def get_prerequisite_chain(self, concept: str) -> List[str]:
        """Return transitive prerequisite chain in teachable order."""
        chain: List[str] = []
        visited: set[str] = set()

        def dfs(node: str) -> None:
            for prerequisite in self.get_prerequisites(node):
                if prerequisite in visited:
                    continue
                dfs(prerequisite)
                visited.add(prerequisite)
                chain.append(prerequisite)

        dfs(concept)
        return chain

    def plan_path(self, start: str, target: str, mastery: Dict[str, float]) -> List[str]:
        """Plan a concept path from current point to target concept.

        The plan uses prerequisite dependencies and drops already-mastered
        non-target concepts to save teaching time.
        """
        if target not in self.concepts:
            raise KeyError(f"Unknown target concept: {target}")

        required = self._collect_required_concepts(target)
        ordered = self._topological_order(target, required)

        if start in ordered:
            ordered = ordered[ordered.index(start) :]

        planned: List[str] = []
        for concept in ordered:
            mastered = mastery.get(concept, 0.0) >= self.mastered_threshold
            if concept != target and mastered:
                continue
            planned.append(concept)

        if target not in planned:
            planned.append(target)

        return self._unique_preserve_order(planned)

    def _load_json(self, file_name: str) -> Dict[str, Any]:
        file_path = self.data_dir / file_name
        with file_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _collect_required_concepts(self, target: str) -> set[str]:
        required: set[str] = set()
        stack = [target]

        while stack:
            concept = stack.pop()
            if concept in required:
                continue
            required.add(concept)
            for prerequisite in self.get_prerequisites(concept):
                stack.append(prerequisite)

        return required

    def _topological_order(self, target: str, required: set[str]) -> List[str]:
        ordered: List[str] = []
        temporary: set[str] = set()
        permanent: set[str] = set()

        def visit(node: str) -> None:
            if node in permanent:
                return
            if node in temporary:
                raise ValueError(f"Cycle detected in prerequisites at {node}")
            temporary.add(node)
            for prerequisite in self.get_prerequisites(node):
                if prerequisite in required:
                    visit(prerequisite)
            temporary.remove(node)
            permanent.add(node)
            ordered.append(node)

        visit(target)
        return ordered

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
