"""Configurable technical skill dictionary for resume / job-description analysis.

Each entry keeps a **canonical display name** (what the UI shows) plus the
aliases that are actually searched for in normalised text.

Add a skill by appending one `Skill(...)` to the relevant category — no other
code needs to change. Matching is case-insensitive and symbol-aware, so:

* ``Java`` does not match inside ``JavaScript``
* ``C`` does not match inside ``C++`` or ``C#``
* ``Git`` does not match inside ``GitHub``
* ``React`` still matches ``React.js``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, Tuple


@dataclass(frozen=True)
class Skill:
    """A single technical skill and the aliases that identify it."""

    name: str
    aliases: Tuple[str, ...] = ()

    @property
    def display_name(self) -> str:
        return self.name

    @property
    def search_aliases(self) -> Tuple[str, ...]:
        """Every string that may identify this skill (canonical name first)."""
        candidates = (self.name.lower(), *self.aliases)
        seen = set()
        ordered = []
        for candidate in candidates:
            key = candidate.strip()
            if key and key not in seen:
                seen.add(key)
                ordered.append(key)
        return tuple(ordered)


# Ordered by category; the ordering is also the order skills are reported in,
# which keeps API responses deterministic.
SKILL_CATEGORIES: Dict[str, Tuple[Skill, ...]] = {
    "Programming": (
        Skill("Java", ("java",)),
        Skill("Python", ("python", "python3")),
        Skill("C", ("c",)),
        Skill("C++", ("c++", "cpp")),
        Skill("C#", ("c#", "csharp", "c sharp")),
        Skill("JavaScript", ("javascript", "java script")),
        Skill("TypeScript", ("typescript", "type script")),
    ),
    "Frontend": (
        Skill("HTML", ("html", "html5")),
        Skill("CSS", ("css", "css3")),
        Skill("React", ("react", "react.js", "reactjs", "react js")),
        Skill("Angular", ("angular", "angularjs", "angular.js")),
        Skill("Vue", ("vue", "vue.js", "vuejs", "vue js")),
        Skill("Tailwind CSS", ("tailwind css", "tailwindcss", "tailwind")),
    ),
    "Backend": (
        Skill("Node.js", ("node.js", "nodejs", "node js")),
        Skill("Express.js", ("express.js", "expressjs", "express js", "express")),
        Skill("Django", ("django",)),
        Skill("Flask", ("flask",)),
        Skill("FastAPI", ("fastapi", "fast api")),
        Skill("Spring Boot", ("spring boot", "springboot", "spring-boot")),
        Skill(".NET", (".net", "dotnet", "asp.net", "net core", ".net core")),
    ),
    "Database": (
        Skill("MongoDB", ("mongodb", "mongo db", "mongo")),
        Skill("MySQL", ("mysql", "my sql")),
        Skill("PostgreSQL", ("postgresql", "postgres")),
        Skill("Redis", ("redis",)),
        Skill("Firebase", ("firebase",)),
    ),
    "Tools": (
        Skill("Git", ("git",)),
        Skill("GitHub", ("github", "git hub")),
        Skill("Docker", ("docker",)),
        Skill("Kubernetes", ("kubernetes", "k8s")),
        Skill("AWS", ("aws", "amazon web services")),
        Skill("Azure", ("azure", "microsoft azure")),
        Skill("CI/CD", ("ci/cd", "cicd", "ci cd", "continuous integration")),
    ),
    "AI/ML": (
        Skill("Machine Learning", ("machine learning", "machine-learning")),
        Skill("Deep Learning", ("deep learning", "deep-learning")),
        Skill("NLP", ("nlp", "natural language processing")),
        Skill("TensorFlow", ("tensorflow", "tensor flow")),
        Skill("PyTorch", ("pytorch", "py torch")),
        Skill("Scikit-learn", ("scikit-learn", "scikit learn", "sklearn")),
        Skill("Pandas", ("pandas",)),
        Skill("NumPy", ("numpy",)),
    ),
    "Concepts": (
        Skill("Data Structures", ("data structures", "data structure", "dsa")),
        Skill("Algorithms", ("algorithms", "algorithm")),
        Skill("OOP", ("oop", "oops", "object oriented programming", "object-oriented programming")),
        Skill("DBMS", ("dbms", "database management system", "database management systems")),
        Skill("Operating Systems", ("operating systems", "operating system")),
        Skill("Computer Networks", ("computer networks", "computer network", "computer networking", "networking")),
        Skill("REST API", ("rest api", "rest apis", "restful api", "rest-api")),
        Skill("System Design", ("system design", "system-design")),
    ),
}


def iter_skills() -> Iterator[Tuple[str, Skill]]:
    """Yield ``(category, skill)`` pairs in dictionary order."""
    for category, skills in SKILL_CATEGORIES.items():
        for skill in skills:
            yield category, skill


def all_skills() -> Tuple[Skill, ...]:
    """Return every configured skill, de-duplicated by display name."""
    seen = set()
    ordered = []
    for _category, skill in iter_skills():
        if skill.name not in seen:
            seen.add(skill.name)
            ordered.append(skill)
    return tuple(ordered)


def skill_names() -> Tuple[str, ...]:
    """Return every configured display name."""
    return tuple(skill.name for skill in all_skills())


def skills_by_category() -> Dict[str, Tuple[str, ...]]:
    """Return display names grouped by category (handy for docs/UI)."""
    return {category: tuple(skill.name for skill in skills) for category, skills in SKILL_CATEGORIES.items()}
