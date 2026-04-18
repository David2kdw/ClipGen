from __future__ import annotations

from .chunking import format_timestamp
from .schemas import ChapterSummary, TranscriptChunk


SYSTEM_PROMPT = """You analyze long-form streamer VOD transcripts.

Output must be useful for short-form clipping and review.
Prefer concrete, timestamp-aware judgments over vague summaries.
"""


def build_chapter_prompt(chunks: list[TranscriptChunk]) -> str:
    rendered_chunks = "\n".join(
        f"- {chunk.chunk_id} [{format_timestamp(chunk.start)} - {format_timestamp(chunk.end)}] {chunk.text}"
        for chunk in chunks
    )
    return f"""Create chapter summaries for this transcript.

Rules:
- Keep chapters in chronological order.
- Each chapter must cover a continuous time span.
- Use the chunk timestamps as anchors.
- Chapter titles should be short and specific.
- Summaries should describe what happened, not generic filler.
- Prefer 4-12 chapters depending on how much the content changes.

Transcript chunks:
{rendered_chunks}
"""


def build_highlight_prompt(
    chunk: TranscriptChunk,
    *,
    min_clip_seconds: int,
    max_clip_seconds: int,
) -> str:
    return f"""Find possible highlight moments inside this transcript chunk.

Target content:
- funny, absurd, or unexpectedly sharp lines
- strong chat/partner interaction
- reversals, escalations, bit payoffs, memorable reactions
- lines that could support a short-form title

Rules:
- Return 0 to 3 candidate highlights.
- Stay inside the chunk time range.
- Suggested start/end must be realistic clip boundaries.
- Keep clips between {min_clip_seconds} and {max_clip_seconds} seconds when possible.
- Score from 0 to 10.
- If nothing stands out, return an empty list.

Chunk:
- id: {chunk.chunk_id}
- range: {format_timestamp(chunk.start)} - {format_timestamp(chunk.end)}
- transcript: {chunk.text}
"""


def build_overall_summary_prompt(
    chapters: list[ChapterSummary],
    highlight_count: int,
) -> str:
    chapter_lines = "\n".join(
        f"- [{format_timestamp(chapter.start)} - {format_timestamp(chapter.end)}] {chapter.title}: {chapter.summary}"
        for chapter in chapters
    )
    return f"""Write a concise markdown summary for the full video.

Requirements:
- Start with a short overall summary paragraph.
- Add a 'Chapters' section with bullet points in chronological order.
- Add a 'Best Clip Candidates' section describing what kinds of moments were selected.
- Keep it compact and review-friendly.
- Assume there are up to {highlight_count} highlight candidates.

Chapter summaries:
{chapter_lines}
"""

