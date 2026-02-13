"""GCP Speech-to-Text v2 API: sync and batch recognition."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from google.cloud.speech_v2 import SpeechClient
from google.cloud.speech_v2.types import cloud_speech


@dataclass(frozen=True)
class TranscriptWord:
    word: str
    start_secs: float
    end_secs: float
    confidence: float


@dataclass(frozen=True)
class TranscriptSegment:
    transcript: str
    confidence: float
    words: tuple[TranscriptWord, ...]
    language_code: str


@dataclass(frozen=True)
class TranscriptionResult:
    segments: tuple[TranscriptSegment, ...]
    detected_language: str


def _build_features(timestamps: bool) -> cloud_speech.RecognitionFeatures:
    return cloud_speech.RecognitionFeatures(
        enable_word_time_offsets=timestamps,
        enable_word_confidence=timestamps,
        enable_automatic_punctuation=True,
    )


def build_config(
    languages: tuple[str, ...],
    model: str,
    timestamps: bool,
) -> cloud_speech.RecognitionConfig:
    """Build a RecognitionConfig for the Speech v2 API."""
    language_codes = list(languages) if languages else ["auto"]

    return cloud_speech.RecognitionConfig(
        auto_decoding_config=cloud_speech.AutoDetectDecodingConfig(),
        language_codes=language_codes,
        model=model,
        features=_build_features(timestamps),
    )


def _parse_results(results: Sequence[cloud_speech.SpeechRecognitionResult]) -> TranscriptionResult:
    """Parse Speech API results into TranscriptionResult."""
    segments: list[TranscriptSegment] = []
    detected_language = ""

    for result in results:
        if not result.alternatives:
            continue

        alt = result.alternatives[0]
        lang = result.language_code or ""
        if lang and not detected_language:
            detected_language = lang

        words: list[TranscriptWord] = []
        for word_info in alt.words:
            start = word_info.start_offset.total_seconds() if word_info.start_offset else 0.0
            end = word_info.end_offset.total_seconds() if word_info.end_offset else 0.0
            words.append(TranscriptWord(
                word=word_info.word,
                start_secs=start,
                end_secs=end,
                confidence=word_info.confidence,
            ))

        segments.append(TranscriptSegment(
            transcript=alt.transcript,
            confidence=alt.confidence,
            words=tuple(words),
            language_code=lang,
        ))

    return TranscriptionResult(
        segments=tuple(segments),
        detected_language=detected_language,
    )


def recognize_sync(
    audio_path: Path,
    config: cloud_speech.RecognitionConfig,
    project: str,
    region: str,
) -> TranscriptionResult:
    """Synchronous recognition for short audio files (<55s, <9MB).

    Reads file content and sends bytes directly to the API.

    Raises:
        google.api_core.exceptions.GoogleAPICallError: On API errors.
    """
    client = SpeechClient(
        client_options={"api_endpoint": f"{region}-speech.googleapis.com"}
    )

    content = audio_path.read_bytes()

    request = cloud_speech.RecognizeRequest(
        recognizer=f"projects/{project}/locations/{region}/recognizers/_",
        config=config,
        content=content,
    )

    response = client.recognize(request=request)
    return _parse_results(list(response.results))


def recognize_batch(
    gcs_uri: str,
    config: cloud_speech.RecognitionConfig,
    project: str,
    region: str,
    timeout: int = 300,
) -> TranscriptionResult:
    """Batch recognition for GCS URIs (long audio).

    Uses InlineOutputConfig to get results directly without a GCS output bucket.

    Raises:
        google.api_core.exceptions.GoogleAPICallError: On API errors.
    """
    client = SpeechClient(
        client_options={"api_endpoint": f"{region}-speech.googleapis.com"}
    )

    file_metadata = cloud_speech.BatchRecognizeFileMetadata(uri=gcs_uri)

    request = cloud_speech.BatchRecognizeRequest(
        recognizer=f"projects/{project}/locations/{region}/recognizers/_",
        config=config,
        files=[file_metadata],
        recognition_output_config=cloud_speech.RecognitionOutputConfig(
            inline_response_config=cloud_speech.InlineOutputConfig(),
        ),
    )

    operation = client.batch_recognize(request=request)
    response = operation.result(timeout=timeout)

    # Batch results are keyed by the input URI
    batch_result = response.results.get(gcs_uri)
    if batch_result is None:
        return TranscriptionResult(segments=(), detected_language="")

    return _parse_results(list(batch_result.transcript.results))
