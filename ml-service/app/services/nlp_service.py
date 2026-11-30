"""NLP service for resume ↔ job-description analysis.

The pipeline implemented here is:

    raw text → normalise → tokenise → remove stopwords
             → TF-IDF (fit on both documents) → cosine similarity  ⇒ match %
             → skill extraction (dictionary + aliases) → skill gap ⇒ coverage %

Technical symbols are deliberately preserved so skill names survive cleaning:

* ``C++`` / ``C#``   — ``+`` and ``#`` are allowed characters
* ``.NET``           — dots are kept, so the leading dot is not lost
* ``Node.js`` / ``React.js`` — internal dots survive
* ``CI/CD`` / ``REST API``   — slashes survive, spaces are normalised

No stemming or lemmatisation is applied: it would collapse distinct technical
terms (``React``/``reactive``, ``Java``/``JavaScript``) and damage skill names.

Two independent signals are produced:

* **Similarity score** — how much vocabulary the resume shares with the job
  description (TF-IDF + cosine similarity).
* **Skill coverage**    — how many of the skills the job asks for are actually
  mentioned in the resume.

Cosine similarity measures textual overlap only. It is *not* a hiring
probability and says nothing about a candidate's real ability.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.utils.skill_dictionary import Skill, all_skills

# Typographic characters that would otherwise split or corrupt tokens.
_CHAR_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2022": " ",
        "\u00a0": " ",
    }
)

# Everything that is not a letter, digit, or a technical symbol we must keep.
_DISALLOWED_CHARS_RE = re.compile(r"[^a-z0-9+#./_\-\s]")
_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_SPLIT_RE = re.compile(r"\s+")

# Characters trimmed from the edges of a token before stopword filtering.
# "+" and "#" are intentionally absent: they are part of C++ / C#.
# Only the given edge is trimmed, so "c++" survives intact.
_LEADING_TRIM = "-._/"
_TRAILING_TRIM = "-._/"

# Resume/JD boilerplate that carries no signal for text similarity.
DOMAIN_STOPWORDS = frozenset(
    {
        "ability", "across", "also", "applicant", "candidate", "candidates",
        "company", "etc", "experience", "experienced", "familiar", "familiarity",
        "good", "including", "knowledge", "like", "must", "new", "plus",
        "preferred", "preferably", "requirements", "responsibilities", "required",
        "role", "should", "strong", "team", "teams", "using", "well", "will",
        "work", "worked", "working", "year", "years",
    }
)

STOPWORDS = frozenset(ENGLISH_STOP_WORDS) | DOMAIN_STOPWORDS

# TF-IDF configuration (unigrams + bigrams keep "rest api"/"machine learning").
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MAX_FEATURES = 20_000
# Documents are pre-tokenised, so split on whitespace instead of \w+, which
# would break "c++", "node.js" and "ci/cd" into fragments.
TFIDF_TOKEN_PATTERN = r"(?u)\S+"


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """Lowercase, unify unicode, strip noise and collapse whitespace.

    Technical symbols (``+ # . / - _``) are preserved on purpose.
    """
    if not text or not isinstance(text, str):
        return ""

    normalized = unicodedata.normalize("NFKC", text).translate(_CHAR_TRANSLATION).lower()
    normalized = _DISALLOWED_CHARS_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    return normalized.strip()


def tokenize(text: str) -> List[str]:
    """Split normalised text into tokens, keeping ``c++`` and ``node.js`` intact."""
    normalized = normalize_text(text)
    if not normalized:
        return []

    tokens: List[str] = []
    for raw_token in _TOKEN_SPLIT_RE.split(normalized):
        token = raw_token.lstrip(_LEADING_TRIM).rstrip(_TRAILING_TRIM)
        if token:
            tokens.append(token)
    return tokens


def remove_stopwords(tokens: Iterable[str]) -> List[str]:
    """Drop English/boilerplate stopwords while keeping single-letter skills like ``c``."""
    return [token for token in tokens if token not in STOPWORDS]


def preprocess_text(text: str) -> str:
    """Return the comparable form of a document (lowercase, no stopwords)."""
    return " ".join(remove_stopwords(tokenize(text)))


# ---------------------------------------------------------------------------
# TF-IDF + cosine similarity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimilarityResult:
    """Textual similarity between a resume and a job description."""

    score: float  # percentage, 0–100
    resume_terms: int
    job_terms: int
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, object]:
        return {
            "score": self.score,
            "resumeTerms": self.resume_terms,
            "jobTerms": self.job_terms,
            "warnings": list(self.warnings),
        }


def compute_similarity(resume_text: str, job_description: str) -> SimilarityResult:
    """Return TF-IDF cosine similarity between the two documents as a percentage.

    The vectorizer is fitted on **both** documents together, so the vocabulary
    reflects the pair being compared rather than either text alone.
    """
    resume_processed = preprocess_text(resume_text)
    job_processed = preprocess_text(job_description)

    resume_terms = len(resume_processed.split()) if resume_processed else 0
    job_terms = len(job_processed.split()) if job_processed else 0

    warnings: List[str] = []
    if resume_terms == 0:
        warnings.append("Resume text is empty after preprocessing; similarity cannot be computed.")
    if job_terms == 0:
        warnings.append("Job description is empty after preprocessing; similarity cannot be computed.")

    if resume_terms == 0 or job_terms == 0:
        return SimilarityResult(0.0, resume_terms, job_terms, tuple(warnings))

    vectorizer = TfidfVectorizer(
        ngram_range=TFIDF_NGRAM_RANGE,
        max_features=TFIDF_MAX_FEATURES,
        sublinear_tf=True,
        lowercase=False,  # already lowercased during preprocessing
        stop_words=None,  # already removed during preprocessing
        token_pattern=TFIDF_TOKEN_PATTERN,
    )

    matrix = vectorizer.fit_transform([resume_processed, job_processed])

    if matrix.shape[1] == 0:
        warnings.append("No shared vocabulary could be vectorised; similarity is 0%.")
        return SimilarityResult(0.0, resume_terms, job_terms, tuple(warnings))

    raw_score = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    if not math.isfinite(raw_score):
        warnings.append("Similarity could not be computed for this pair; returning 0%.")
        raw_score = 0.0

    score = round(max(0.0, min(1.0, raw_score)) * 100, 2)
    return SimilarityResult(score, resume_terms, job_terms, tuple(warnings))


# ---------------------------------------------------------------------------
# Skill extraction
# ---------------------------------------------------------------------------

_SKILL_PATTERN_CACHE: Dict[str, re.Pattern[str]] = {}


def _skill_pattern(skill: Skill) -> re.Pattern[str]:
    """Compile one symbol-aware pattern per skill (cached).

    The lookarounds act as word boundaries that respect technical tokens, so
    ``java`` never matches inside ``javascript`` and ``c`` never matches inside
    ``c++``/``c#``.
    """
    cached = _SKILL_PATTERN_CACHE.get(skill.name)
    if cached is not None:
        return cached

    alternatives = "|".join(re.escape(alias) for alias in skill.search_aliases)
    pattern = re.compile(rf"(?<![a-z0-9+#.])(?:{alternatives})(?![a-z0-9+#])")
    _SKILL_PATTERN_CACHE[skill.name] = pattern
    return pattern


def extract_skills(text: str) -> List[str]:
    """Return the canonical display names of every dictionary skill found in ``text``.

    Results follow the dictionary order (category, then declaration order) so
    repeated calls produce identical output.
    """
    normalized = normalize_text(text)
    if not normalized:
        return []

    found: List[str] = []
    for skill in all_skills():
        if _skill_pattern(skill).search(normalized):
            found.append(skill.name)
    return found


# ---------------------------------------------------------------------------
# Skill gap analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SkillGapResult:
    """Comparison between the skills a job asks for and the skills a resume shows."""

    required_skills: Tuple[str, ...] = ()
    resume_skills: Tuple[str, ...] = ()
    matching_skills: Tuple[str, ...] = ()
    missing_skills: Tuple[str, ...] = ()
    additional_skills: Tuple[str, ...] = ()
    total_required_skills: int = 0
    matched_required_skills: int = 0
    coverage: Optional[float] = None  # percentage, or None when the JD has no known skills

    def to_dict(self) -> Dict[str, object]:
        return {
            "skillCoverage": self.coverage,
            "matchingSkills": list(self.matching_skills),
            "missingSkills": list(self.missing_skills),
            "additionalSkills": list(self.additional_skills),
            "requiredSkills": list(self.required_skills),
            "resumeSkills": list(self.resume_skills),
            "totalRequiredSkills": self.total_required_skills,
            "matchedRequiredSkills": self.matched_required_skills,
        }


def analyze_skill_gap(resume_text: str, job_description: str) -> SkillGapResult:
    """Compare skills found in the job description against skills in the resume."""
    required = extract_skills(job_description)
    resume = extract_skills(resume_text)

    required_set = set(required)
    resume_set = set(resume)

    matching = tuple(skill for skill in required if skill in resume_set)
    missing = tuple(skill for skill in required if skill not in resume_set)
    additional = tuple(skill for skill in resume if skill not in required_set)

    total_required = len(required)
    matched_required = len(matching)
    coverage = round((matched_required / total_required) * 100, 2) if total_required else None

    return SkillGapResult(
        required_skills=tuple(required),
        resume_skills=tuple(resume),
        matching_skills=matching,
        missing_skills=missing,
        additional_skills=additional,
        total_required_skills=total_required,
        matched_required_skills=matched_required,
        coverage=coverage,
    )


# ---------------------------------------------------------------------------
# Combined report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResumeMatchReport:
    """Full resume ↔ job-description analysis returned by the API."""

    similarity: SimilarityResult
    skill_gap: SkillGapResult
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "similarityScore": self.similarity.score,
            "skillCoverage": self.skill_gap.coverage,
            "matchingSkills": list(self.skill_gap.matching_skills),
            "missingSkills": list(self.skill_gap.missing_skills),
            "additionalSkills": list(self.skill_gap.additional_skills),
            "requiredSkills": list(self.skill_gap.required_skills),
            "resumeSkills": list(self.skill_gap.resume_skills),
            "totalRequiredSkills": self.skill_gap.total_required_skills,
            "matchedRequiredSkills": self.skill_gap.matched_required_skills,
            "warnings": list(self.warnings),
        }
        return payload


def analyze_resume_match(resume_text: str, job_description: str) -> ResumeMatchReport:
    """Run the complete pipeline and return similarity + skill-gap results."""
    similarity = compute_similarity(resume_text, job_description)
    skill_gap = analyze_skill_gap(resume_text, job_description)

    warnings = list(similarity.warnings)
    if skill_gap.total_required_skills == 0:
        warnings.append(
            "No known technical skills were detected in the job description, "
            "so skill coverage is not applicable."
        )
    if not resume_text.strip() and similarity.resume_terms == 0:
        warnings.append("Resume text was empty; only the job description was analysed.")
    if not job_description.strip():
        warnings.append("Job description was empty; only the resume was analysed.")

    # Preserve order while removing duplicates.
    deduped: List[str] = []
    for warning in warnings:
        if warning not in deduped:
            deduped.append(warning)

    return ResumeMatchReport(similarity=similarity, skill_gap=skill_gap, warnings=tuple(deduped))


class NLPService:
    """Entry point for the NLP pipeline used by the HTTP layer."""

    stopwords: frozenset = STOPWORDS

    def normalize_text(self, text: str) -> str:
        """Return cleaned, normalised text suitable for vectorisation."""
        return normalize_text(text)

    def tokenize(self, text: str) -> List[str]:
        """Return cleaned tokens, with technical symbols preserved."""
        return tokenize(text)

    def preprocess_text(self, text: str) -> str:
        """Return the stopword-filtered document string."""
        return preprocess_text(text)

    def extract_skills(self, text: str) -> List[str]:
        """Return the dictionary skills detected in a resume or job description."""
        return extract_skills(text)

    def compute_similarity(self, resume_text: str, job_description: str) -> SimilarityResult:
        """Return the TF-IDF cosine similarity for the pair."""
        return compute_similarity(resume_text, job_description)

    def analyze_skill_gap(self, resume_text: str, job_description: str) -> SkillGapResult:
        """Return matching, missing and additional skills plus coverage."""
        return analyze_skill_gap(resume_text, job_description)

    def match_resume_to_job(self, resume_text: str, job_description: str) -> Dict[str, object]:
        """Return the full analysis as a JSON-ready dictionary."""
        return analyze_resume_match(resume_text, job_description).to_dict()

    def analyze_match(self, resume_text: str, job_description: str) -> ResumeMatchReport:
        """Return the full analysis report."""
        return analyze_resume_match(resume_text, job_description)


nlp_service = NLPService()
