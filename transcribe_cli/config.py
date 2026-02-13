"""Constants, model specs, and language codes for transcribe-cli."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    description: str
    supports_word_timestamps: bool
    supports_auto_detect: bool


MODELS: dict[str, ModelSpec] = {
    "chirp_2": ModelSpec(
        name="chirp_2",
        description="Chirp 2 — strong multilingual, word-level timestamps",
        supports_word_timestamps=True,
        supports_auto_detect=True,
    ),
    "chirp_3": ModelSpec(
        name="chirp_3",
        description="Chirp 3 — latest model, no word timestamps yet",
        supports_word_timestamps=False,
        supports_auto_detect=True,
    ),
}

DEFAULT_MODEL = "chirp_2"
DEFAULT_REGION = "us-central1"

SUPPORTED_EXTENSIONS = frozenset({
    ".wav", ".mp3", ".flac", ".ogg", ".opus",
    ".m4a", ".aac", ".wma", ".webm",
})

# Sync API limits (Speech v2)
SYNC_MAX_DURATION_SECS = 55
SYNC_MAX_SIZE_BYTES = 9 * 1024 * 1024  # 9 MB

COMMON_LANGUAGES: list[tuple[str, str]] = [
    ("en-US", "English (US)"),
    ("en-GB", "English (UK)"),
    ("es-ES", "Spanish (Spain)"),
    ("es-419", "Spanish (Latin America)"),
    ("de-DE", "German"),
    ("fr-FR", "French"),
    ("pt-BR", "Portuguese (Brazil)"),
    ("pt-PT", "Portuguese (Portugal)"),
    ("it-IT", "Italian"),
    ("nl-NL", "Dutch"),
    ("ja-JP", "Japanese"),
    ("ko-KR", "Korean"),
    ("zh-CN", "Chinese (Simplified)"),
    ("zh-TW", "Chinese (Traditional)"),
    ("ru-RU", "Russian"),
    ("ar-XA", "Arabic"),
    ("hi-IN", "Hindi"),
    ("tr-TR", "Turkish"),
    ("pl-PL", "Polish"),
    ("sv-SE", "Swedish"),
    ("da-DK", "Danish"),
    ("fi-FI", "Finnish"),
    ("no-NO", "Norwegian"),
    ("uk-UA", "Ukrainian"),
    ("cs-CZ", "Czech"),
    ("ro-RO", "Romanian"),
    ("hu-HU", "Hungarian"),
    ("el-GR", "Greek"),
    ("he-IL", "Hebrew"),
    ("th-TH", "Thai"),
    ("vi-VN", "Vietnamese"),
    ("id-ID", "Indonesian"),
    ("ms-MY", "Malay"),
    ("tl-PH", "Filipino (Tagalog)"),
]
