from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(slots=True)
class TranscriptSegment:
    start: float
    end: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TranscriptChunk:
    chunk_id: str
    start: float
    end: float
    text: str
    segment_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ChapterSummary:
    title: str
    start: float
    end: float
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class HighlightCandidate:
    id: str
    start: float
    end: float
    duration: float
    score: float
    title: str
    reason: str
    excerpt: str
    source_chunk_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AnalysisBundle:
    chapters: list[ChapterSummary]
    highlights: list[HighlightCandidate]
    overall_summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "chapters": [item.to_dict() for item in self.chapters],
            "highlights": [item.to_dict() for item in self.highlights],
            "overall_summary": self.overall_summary,
        }

