from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .schemas import TranscriptSegment


def find_ffmpeg_binary() -> str:
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    workspace_root = Path(__file__).resolve().parent.parent
    local_ffmpeg_root = workspace_root / "tools" / "ffmpeg"
    if local_ffmpeg_root.exists():
        matches = sorted(local_ffmpeg_root.glob("**/bin/ffmpeg.exe"))
        if matches:
            return str(matches[-1])

    raise RuntimeError(
        "ffmpeg was not found in PATH or in the local tools\\ffmpeg directory. "
        "Install ffmpeg before running ClipGen."
    )


def ensure_ffmpeg_available() -> None:
    find_ffmpeg_binary()


def extract_audio(video_path: Path, output_audio_path: Path) -> Path:
    ffmpeg_binary = find_ffmpeg_binary()
    output_audio_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_binary,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_audio_path),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(exc.stderr.strip() or "ffmpeg failed to extract audio.") from exc
    return output_audio_path


def transcribe_audio(
    audio_path: Path,
    *,
    language: str = "auto",
    model_size: str = "small",
) -> list[TranscriptSegment]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Install dependencies from requirements.txt first."
        ) from exc

    whisper_language = None if language == "auto" else language
    workspace_root = Path(__file__).resolve().parent.parent
    cache_root = workspace_root / ".cache"
    hf_home = cache_root / "huggingface"
    model_cache = cache_root / "whisper"
    hf_home.mkdir(parents=True, exist_ok=True)
    model_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_home / "hub"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    try:
        model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            download_root=str(model_cache),
        )
    except Exception:
        model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="float32",
            download_root=str(model_cache),
        )
    segments, _ = model.transcribe(
        str(audio_path),
        language=whisper_language,
        vad_filter=True,
    )
    transcript: list[TranscriptSegment] = []
    for segment in segments:
        text = (segment.text or "").strip()
        if not text:
            continue
        transcript.append(
            TranscriptSegment(
                start=float(segment.start),
                end=float(segment.end),
                text=text,
            )
        )
    return transcript
