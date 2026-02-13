#!/usr/bin/env python3
"""Transcribe CLI - Transcribe audio using Google Cloud Speech-to-Text v2 (Chirp)."""

import os
import subprocess
import sys
from pathlib import Path

import click
from google.api_core.exceptions import GoogleAPICallError, NotFound, PermissionDenied
from rich.console import Console

from . import __version__
from .audio import exceeds_sync_limits, get_audio_metadata, is_gcs_uri, validate_local_file
from .client import build_config, recognize_batch, recognize_sync
from .config import COMMON_LANGUAGES, DEFAULT_MODEL, DEFAULT_REGION, MODELS
from .formatters import format_json, format_srt, format_text

console = Console(stderr=True)


def _resolve_project(project: str | None) -> str:
    """Resolve GCP project ID from flag, env var, or gcloud config.

    Raises:
        click.ClickException: If no project can be resolved.
    """
    if project:
        return project

    env_project = os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("GCLOUD_PROJECT")
    if env_project:
        return env_project

    try:
        result = subprocess.run(
            ["gcloud", "config", "get-value", "project"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        gcloud_project = result.stdout.strip()
        if gcloud_project and gcloud_project != "(unset)":
            return gcloud_project
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    raise click.ClickException(
        "No GCP project specified. Use --project, set GOOGLE_CLOUD_PROJECT, "
        "or configure gcloud: gcloud config set project PROJECT_ID"
    )


def _display_languages() -> None:
    """Display common language codes and exit."""
    console.print("\n[bold]Common language codes:[/bold]\n")
    for code, name in COMMON_LANGUAGES:
        console.print(f"  {code:<10} {name}")
    console.print("\n[dim]Use -l/--language to specify (repeatable, max 3).[/dim]")
    console.print("[dim]Omit for automatic language detection.[/dim]\n")


@click.command()
@click.argument("audio_source", required=False)
@click.option(
    "-l",
    "--language",
    "languages",
    multiple=True,
    help="Language code (repeatable, max 3). Default: auto-detect.",
)
@click.option(
    "-m",
    "--model",
    type=click.Choice(list(MODELS.keys())),
    default=DEFAULT_MODEL,
    help="Speech model.",
)
@click.option(
    "-f",
    "--format",
    "output_format",
    type=click.Choice(["text", "srt", "json"]),
    default="text",
    help="Output format.",
)
@click.option(
    "-o",
    "--output",
    type=click.Path(),
    help="Write to file (default: stdout).",
)
@click.option(
    "--timestamps",
    is_flag=True,
    help="Include word timestamps in text output.",
)
@click.option(
    "--region",
    default=DEFAULT_REGION,
    help="GCP region.",
)
@click.option(
    "--project",
    default=None,
    help="GCP project ID (default: from gcloud config).",
)
@click.option(
    "--list-languages",
    is_flag=True,
    help="List common language codes and exit.",
)
@click.option(
    "-v",
    "--verbose",
    is_flag=True,
    help="Detailed progress output.",
)
@click.version_option(version=__version__, prog_name="transcribe-cli")
def cli(
    audio_source: str | None,
    languages: tuple[str, ...],
    model: str,
    output_format: str,
    output: str | None,
    timestamps: bool,
    region: str,
    project: str | None,
    list_languages: bool,
    verbose: bool,
) -> None:
    """Transcribe audio files using Google Cloud Speech-to-Text v2 (Chirp).

    AUDIO_SOURCE can be a local file path or a gs:// URI.

    \b
    Examples:
        transcribe recording.mp3
        transcribe interview.wav -l es-ES -f srt -o subs.srt
        transcribe gs://bucket/audio.flac -l en-US -l de-DE
        transcribe podcast.m4a -f json --timestamps
    """
    if list_languages:
        _display_languages()
        sys.exit(0)

    if not audio_source:
        click.echo("Error: Missing required argument 'AUDIO_SOURCE'.", err=True)
        click.echo("Try 'transcribe --help' for usage information.", err=True)
        sys.exit(1)

    if len(languages) > 3:
        raise click.ClickException("Maximum 3 language codes allowed.")

    # Auto-switch to chirp_2 if SRT requested (chirp_3 lacks word timestamps)
    effective_model = model
    if output_format == "srt" and model == "chirp_3":
        console.print(
            "[yellow]Note:[/yellow] SRT requires word timestamps. "
            "Switching from chirp_3 to chirp_2."
        )
        effective_model = "chirp_2"

    # Enable timestamps for SRT format
    effective_timestamps = timestamps or output_format == "srt"

    resolved_project = _resolve_project(project)

    if verbose:
        console.print(f"Project: {resolved_project}")
        console.print(f"Region: {region}")
        console.print(f"Model: {effective_model}")
        lang_display = ", ".join(languages) if languages else "auto-detect"
        console.print(f"Languages: {lang_display}")
        console.print(f"Format: {output_format}")

    config = build_config(
        languages=languages,
        model=effective_model,
        timestamps=effective_timestamps,
    )

    use_gcs = is_gcs_uri(audio_source)

    try:
        if use_gcs:
            if verbose:
                console.print(f"Source: GCS URI ({audio_source})")

            with console.status("Transcribing (batch)..."):
                result = recognize_batch(
                    gcs_uri=audio_source,
                    config=config,
                    project=resolved_project,
                    region=region,
                )
        else:
            file_path = validate_local_file(audio_source)
            metadata = get_audio_metadata(file_path)

            if verbose:
                duration_str = f"{metadata.duration_secs:.1f}s" if metadata.duration_secs else "unknown"
                size_mb = metadata.size_bytes / (1024 * 1024)
                console.print(f"Source: {file_path.name} ({duration_str}, {size_mb:.1f}MB)")

            if exceeds_sync_limits(metadata):
                raise click.ClickException(
                    f"File exceeds sync API limits "
                    f"({metadata.duration_secs:.0f}s / {metadata.size_bytes / 1024 / 1024:.1f}MB). "
                    f"Upload to GCS and use: transcribe gs://bucket/file"
                )

            with console.status("Transcribing..."):
                result = recognize_sync(
                    audio_path=file_path,
                    config=config,
                    project=resolved_project,
                    region=region,
                )

    except FileNotFoundError as e:
        raise click.ClickException(str(e)) from e
    except ValueError as e:
        raise click.ClickException(str(e)) from e
    except PermissionDenied as e:
        raise click.ClickException(
            "Permission denied. Check that:\n"
            "  1. Speech-to-Text API is enabled: "
            "gcloud services enable speech.googleapis.com\n"
            "  2. You're authenticated: gcloud auth application-default login"
        ) from e
    except NotFound as e:
        raise click.ClickException(
            "API not found. Enable the Speech-to-Text API:\n"
            "  gcloud services enable speech.googleapis.com "
            f"--project={resolved_project}"
        ) from e
    except GoogleAPICallError as e:
        raise click.ClickException(f"Transcription failed: {e}") from e

    if not result.segments:
        console.print("[yellow]No speech detected in audio.[/yellow]")
        sys.exit(0)

    if verbose and result.detected_language:
        console.print(f"Detected language: {result.detected_language}")

    # Format output
    if output_format == "srt":
        formatted = format_srt(result)
    elif output_format == "json":
        formatted = format_json(result)
    else:
        formatted = format_text(result, timestamps=effective_timestamps)

    # Write output
    if output:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(formatted, encoding="utf-8")
        console.print(f"[green]Written to {output_path}[/green]")
    else:
        click.echo(formatted)


if __name__ == "__main__":
    cli()
