"""Request/response schemas for ``POST /api/ml/resume-match``.

The JSON contract uses camelCase (to match the Node.js/React side) while the
Python code stays snake_case.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

# A resume with ~30 pages still fits comfortably; anything larger is rejected
# instead of being vectorised.
MAX_RESUME_CHARS = 50_000
MAX_JOB_DESCRIPTION_CHARS = 50_000


class ResumeMatchRequest(BaseModel):
    """Resume text plus the job description to compare it against."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    resume_text: str = Field(
        ...,
        alias="resumeText",
        max_length=MAX_RESUME_CHARS,
        description="Extracted resume text (PDF text extraction happens in Node.js).",
    )
    job_description: str = Field(
        ...,
        alias="jobDescription",
        max_length=MAX_JOB_DESCRIPTION_CHARS,
        description="Full job description text.",
    )

    @field_validator("resume_text")
    @classmethod
    def _validate_resume_text(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Resume text must not be empty. Upload a PDF with extractable text.")
        return value.strip()

    @field_validator("job_description")
    @classmethod
    def _validate_job_description(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Job description must not be empty.")
        return value.strip()


class ResumeMatchData(BaseModel):
    """Analysis result for one resume/job-description pair."""

    model_config = ConfigDict(populate_by_name=True)

    similarity_score: float = Field(alias="similarityScore", ge=0, le=100)
    skill_coverage: Optional[float] = Field(
        default=None,
        alias="skillCoverage",
        ge=0,
        le=100,
        description="Null when the job description contains no recognised technical skills.",
    )
    matching_skills: List[str] = Field(default_factory=list, alias="matchingSkills")
    missing_skills: List[str] = Field(default_factory=list, alias="missingSkills")
    additional_skills: List[str] = Field(default_factory=list, alias="additionalSkills")
    required_skills: List[str] = Field(default_factory=list, alias="requiredSkills")
    resume_skills: List[str] = Field(default_factory=list, alias="resumeSkills")
    total_required_skills: int = Field(default=0, alias="totalRequiredSkills", ge=0)
    matched_required_skills: int = Field(default=0, alias="matchedRequiredSkills", ge=0)
    warnings: List[str] = Field(default_factory=list)


class ResumeMatchResponse(BaseModel):
    """Envelope used by every success response of the ML API."""

    success: bool = True
    data: ResumeMatchData
