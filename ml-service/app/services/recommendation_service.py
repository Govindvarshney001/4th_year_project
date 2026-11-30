"""Personalised recommendation placeholder.

Planned for a later phase: turn NLP skill gaps and predicted performance into
concrete study/improvement recommendations for a candidate.

Nothing is implemented yet — these are interface stubs only.
"""

from __future__ import annotations

from typing import Dict, List, Mapping


class RecommendationService:
    """Interface for recommendation generation. Implemented in a later phase."""

    def recommend_focus_areas(self, skill_gaps: List[str]) -> List[str]:
        """Return ordered focus areas derived from the detected skill gaps."""
        raise NotImplementedError("Focus-area recommendations are implemented in a later phase.")

    def build_action_plan(self, signals: Mapping[str, float]) -> Dict[str, object]:
        """Return a short, prioritised improvement plan for the candidate."""
        raise NotImplementedError("Action-plan generation is implemented in a later phase.")
