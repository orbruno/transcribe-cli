"""Audio file validation, metadata extraction, and GCS URI detection."""

from dataclasses import dataclass
from pathlib import Path

from mutagen import File as MutagenFile

from .config import SUPPORTED_EXTENSIONS, SYNC_MAX_DURATION_SECS, SYNC_MAX_SIZE_BYTES


@dataclass(frozen=True)
class AudioMetadata:
    duration_secs: float
    size_bytes: int
    extension: str


def is_gcs_uri(source: str) -> bool:
    """Check if the source is a Google Cloud Storage URI."""
    return source.startswith("gs://")


def validate_local_file(path: str) -> Path:
    """Validate that a local audio file exists and has a supported extension.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension is not supported.
    """
    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported format '{file_path.suffix}'. "
            f"Supported: {supported}"
        )

    return file_path


def get_audio_metadata(path: Path) -> AudioMetadata:
    """Extract duration and size from a local audio file.

    Falls back to size-only metadata if mutagen cannot read the file.
    """
    size_bytes = path.stat().st_size
    duration_secs = 0.0

    audio = MutagenFile(str(path))
    if audio is not None and audio.info is not None:
        duration_secs = audio.info.length

    return AudioMetadata(
        duration_secs=duration_secs,
        size_bytes=size_bytes,
        extension=path.suffix.lower(),
    )


def exceeds_sync_limits(metadata: AudioMetadata) -> bool:
    """Check if audio exceeds sync API limits (55s or 9MB)."""
    return (
        metadata.duration_secs > SYNC_MAX_DURATION_SECS
        or metadata.size_bytes > SYNC_MAX_SIZE_BYTES
    )
