from __future__ import annotations

from dataclasses import replace
from typing import Iterable

from .schemas import HighlightCandidate, TranscriptChunk, TranscriptSegment


def format_timestamp(seconds: float) -> str:
    total_seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def normalize_text(text: str) -> str:
    return " ".join(text.split()).strip()


def clean_transcript(
    segments: Iterable[TranscriptSegment],
    *,
    min_duration: float = 0.35,
    min_chars: int = 2,
) -> list[TranscriptSegment]:
    cleaned: list[TranscriptSegment] = []
    for segment in segments:
        text = normalize_text(segment.text)
        duration = max(0.0, segment.end - segment.start)
        if not text:
            continue
        if duration < min_duration and len(text) < min_chars:
            continue
        cleaned.append(replace(segment, text=text))
    return cleaned


def merge_short_segments(
    segments: Iterable[TranscriptSegment],
    *,
    max_gap: float = 1.25,
    target_chars: int = 180,
) -> list[TranscriptSegment]:
    merged: list[TranscriptSegment] = []
    buffer: TranscriptSegment | None = None
    for segment in segments:
        if buffer is None:
            buffer = segment
            continue
        gap = segment.start - buffer.end
        can_merge = gap <= max_gap and len(buffer.text) < target_chars
        if can_merge:
            buffer = TranscriptSegment(
                start=buffer.start,
                end=segment.end,
                text=f"{buffer.text} {segment.text}".strip(),
            )
            continue
        merged.append(buffer)
        buffer = segment
    if buffer is not None:
        merged.append(buffer)
    return merged


def build_analysis_chunks(
    segments: Iterable[TranscriptSegment],
    *,
    target_seconds: float = 45.0,
    max_seconds: float = 75.0,
    max_chars: int = 1600,
) -> list[TranscriptChunk]:
    chunks: list[TranscriptChunk] = []
    chunk_segments: list[TranscriptSegment] = []
    chunk_start: float | None = None
    char_count = 0

    for segment in segments:
        if chunk_start is None:
            chunk_start = segment.start
        projected_seconds = segment.end - chunk_start
        projected_chars = char_count + len(segment.text)
        force_flush = (
            chunk_segments
            and (
                projected_seconds > max_seconds
                or (projected_seconds >= target_seconds and projected_chars >= max_chars)
            )
        )
        if force_flush:
            chunks.append(_make_chunk(len(chunks) + 1, chunk_segments))
            chunk_segments = []
            chunk_start = segment.start
            char_count = 0

        chunk_segments.append(segment)
        char_count += len(segment.text)

    if chunk_segments:
        chunks.append(_make_chunk(len(chunks) + 1, chunk_segments))
    return chunks


def _make_chunk(index: int, segments: list[TranscriptSegment]) -> TranscriptChunk:
    text = " ".join(segment.text for segment in segments).strip()
    return TranscriptChunk(
        chunk_id=f"chunk-{index:04d}",
        start=segments[0].start,
        end=segments[-1].end,
        text=text,
        segment_count=len(segments),
    )


def merge_highlight_candidates(
    highlights: Iterable[HighlightCandidate],
    *,
    max_gap: float = 6.0,
) -> list[HighlightCandidate]:
    ordered = sorted(highlights, key=lambda item: (item.start, item.end))
    if not ordered:
        return []

    merged: list[HighlightCandidate] = [ordered[0]]
    for item in ordered[1:]:
        current = merged[-1]
        if item.start <= current.end + max_gap:
            new_start = min(current.start, item.start)
            new_end = max(current.end, item.end)
            merged[-1] = HighlightCandidate(
                id=current.id,
                start=new_start,
                end=new_end,
                duration=new_end - new_start,
                score=max(current.score, item.score),
                title=current.title if current.score >= item.score else item.title,
                reason=current.reason if len(current.reason) >= len(item.reason) else item.reason,
                excerpt=current.excerpt if len(current.excerpt) >= len(item.excerpt) else item.excerpt,
                source_chunk_ids=sorted(set(current.source_chunk_ids + item.source_chunk_ids)),
            )
        else:
            merged.append(item)

    for index, item in enumerate(merged, start=1):
        item.id = f"highlight-{index:03d}"
        item.duration = item.end - item.start
    return merged


def select_top_highlights(
    highlights: Iterable[HighlightCandidate],
    *,
    limit: int,
) -> list[HighlightCandidate]:
    return sorted(
        highlights,
        key=lambda item: (-item.score, item.start, item.end),
    )[:limit]

