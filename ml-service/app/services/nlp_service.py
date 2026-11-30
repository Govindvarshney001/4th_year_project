"""NLP service placeholder.

Planned for Phase 2: text cleaning, tokenisation, skill/entity extraction and
TF-IDF + cosine-similarity resume-to-job-description matching with skill gap
detection.

Nothing is implemented yet — these are interface stubs only.
"""

from __future__ import annotations

from typing import Dict, List


class NLPService:
    """Interface for NLP helpers. Phase 2 will provide the implementation."""

    def normalize_text(self, text: str) -> str:
        """Return cleaned, normalised text suitable for vectorisation."""
        raise NotImplementedError("Text normalisation is implemented in Phase 2.")

    def extract_skills(self, text: str) -> List[str]:
        """Return the skills detected in a resume or job description."""
        raise NotImplementedError("Skill extraction is implemented in Phase 2.")

    def match_resume_to_job(self, resume_text: str, job_description: str) -> Dict[str, object]:
        """Return a similarity score and skill-gap report for the pair."""
        raise NotImplementedError("Resume/JD matching is implemented in Phase 2.")
