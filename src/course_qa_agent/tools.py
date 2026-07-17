"""Phase 4: structured-fact tools, deliberately not retrieval.

list_lessons() and get_lesson_status() read facts directly off the filesystem
(lesson folder names, presence of retrospective.md) instead of going through
embeddings/vector search. Per ai-career-path/02-design.md §1 and
phase4-concepts.md Concept 2, this is what lets the agent demonstrate the
RAG-vs-tool-call distinction: some questions have an exact structured answer
that retrieval (top-k similarity) would only approximate.
"""

import re
from pathlib import Path

from langchain_core.tools import tool

LESSON_CORPUS = Path.home() / "Projects" / "LLM-CODING-COURSE" / "docs"


def _lesson_number(folder: Path) -> int | None:
    match = re.match(r"lesson-(\d+)", folder.name)
    return int(match.group(1)) if match else None


def _lesson_folders() -> list[Path]:
    return sorted(
        (p for p in LESSON_CORPUS.glob("lesson-*") if p.is_dir()),
        key=lambda p: _lesson_number(p) or 0,
    )


@tool
def list_lessons() -> list[int]:
    """Return the full list of lesson numbers that exist in the course corpus.

    Use this for questions about how many lessons exist or which lesson
    numbers are present — an exact filesystem count, not a similarity search.
    """
    return [n for n in (_lesson_number(f) for f in _lesson_folders()) if n is not None]


@tool
def get_lesson_status(lesson_number: int) -> dict:
    """Check whether a given lesson has a retrospective written yet.

    Use this for yes/no questions about a specific lesson's status (e.g.
    "does lesson 20 have a retrospective?") — a direct file-existence check,
    not a content search.
    """
    for folder in _lesson_folders():
        if _lesson_number(folder) == lesson_number:
            has_retro = (folder / "retrospective.md").exists()
            return {"lesson_number": lesson_number, "has_retrospective": has_retro}
    return {"lesson_number": lesson_number, "error": "lesson not found"}
