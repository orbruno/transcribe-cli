"""Output formatters: text, SRT, and JSON."""

import json
from dataclasses import asdict

from .client import TranscriptionResult, TranscriptWord


def _format_timestamp_mmss(secs: float) -> str:
    """Format seconds as [MM:SS]."""
    minutes = int(secs) // 60
    seconds = int(secs) % 60
    return f"[{minutes:02d}:{seconds:02d}]"


def _format_timestamp_srt(secs: float) -> str:
    """Format seconds as HH:MM:SS,mmm for SRT."""
    hours = int(secs) // 3600
    minutes = (int(secs) % 3600) // 60
    seconds = int(secs) % 60
    millis = round((secs - int(secs)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def format_text(result: TranscriptionResult, timestamps: bool = False) -> str:
    """Format transcription as plain text.

    If timestamps is True, prefixes each segment with [MM:SS].
    """
    lines: list[str] = []

    for segment in result.segments:
        if timestamps and segment.words:
            start = segment.words[0].start_secs
            prefix = _format_timestamp_mmss(start)
            lines.append(f"{prefix} {segment.transcript}")
        else:
            lines.append(segment.transcript)

    return "\n".join(lines)


def _group_words_into_subtitles(
    words: list[TranscriptWord],
    max_words: int = 10,
) -> list[tuple[float, float, str]]:
    """Group words into subtitle segments of max_words each.

    Returns list of (start_secs, end_secs, text) tuples.
    """
    subtitles: list[tuple[float, float, str]] = []
    current_words: list[TranscriptWord] = []

    for word in words:
        current_words.append(word)

        if len(current_words) >= max_words:
            start = current_words[0].start_secs
            end = current_words[-1].end_secs
            text = " ".join(w.word for w in current_words)
            subtitles.append((start, end, text))
            current_words = []

    if current_words:
        start = current_words[0].start_secs
        end = current_words[-1].end_secs
        text = " ".join(w.word for w in current_words)
        subtitles.append((start, end, text))

    return subtitles


def format_srt(result: TranscriptionResult) -> str:
    """Format transcription as SRT subtitles.

    Groups words into segments of ~10 words each. Requires word timestamps.

    Raises:
        ValueError: If no word-level timestamps are available.
    """
    all_words: list[TranscriptWord] = []
    for segment in result.segments:
        all_words.extend(segment.words)

    if not all_words:
        raise ValueError(
            "SRT format requires word-level timestamps, but none were returned. "
            "Use chirp_2 model with --timestamps, or use text/json format instead."
        )

    subtitles = _group_words_into_subtitles(all_words)

    lines: list[str] = []
    for idx, (start, end, text) in enumerate(subtitles, start=1):
        lines.append(str(idx))
        lines.append(f"{_format_timestamp_srt(start)} --> {_format_timestamp_srt(end)}")
        lines.append(text)
        lines.append("")

    return "\n".join(lines)


def format_json(result: TranscriptionResult) -> str:
    """Format transcription as structured JSON."""
    output = {
        "detected_language": result.detected_language,
        "segments": [
            {
                "transcript": seg.transcript,
                "confidence": seg.confidence,
                "language_code": seg.language_code,
                "words": [asdict(w) for w in seg.words],
            }
            for seg in result.segments
        ],
    }

    return json.dumps(output, indent=2, ensure_ascii=False)
