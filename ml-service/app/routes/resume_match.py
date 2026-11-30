"""Resume ↔ job-description matching endpoint.

``POST /api/ml/resume-match`` is internal: the Node.js backend calls it, never
the browser.
"""

from __future__ import annotations

from fastapi import APIRouter

from app.schemas.resume_match import ResumeMatchData, ResumeMatchRequest, ResumeMatchResponse
from app.services.nlp_service import nlp_service

router = APIRouter(prefix="/api/ml", tags=["resume matching"])


@router.post(
    "/resume-match",
    response_model=ResumeMatchResponse,
    summary="Compare a resume against a job description",
    description=(
        "Runs the NLP pipeline (preprocessing → TF-IDF → cosine similarity plus "
        "skill extraction and gap analysis) and returns both signals.\n\n"
        "The similarity score measures textual overlap only — it is not a hiring "
        "probability or a prediction of job suitability."
    ),
)
async def resume_match(payload: ResumeMatchRequest) -> ResumeMatchResponse:
    report = nlp_service.analyze_match(payload.resume_text, payload.job_description)
    return ResumeMatchResponse(data=ResumeMatchData(**report.to_dict()))
