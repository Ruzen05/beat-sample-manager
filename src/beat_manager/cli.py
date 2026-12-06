"""Typer + Rich command-line interface for Beat & Sample Manager."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from beat_manager import __version__
from beat_manager.config import Settings
from beat_manager.db import Database
from beat_manager.models import Track
from beat_manager.services.audio_analyzer import analyze_audio
from beat_manager.services.library import (
    LibraryService,
    NotFoundError,
    PathSecurityError,
    PlaylistExistsError,
)

app = typer.Typer(
    name="beat-manager",
    help="Beat & Sample Library Manager with pure-NumPy DSP BPM, Key & Mood detection.",
    no_args_is_help=True,
)
playlist_app = typer.Typer(help="Create, inspect, populate, and export M3U playlists.")
app.add_typer(playlist_app, name="playlist")

console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"beat-manager v{__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show application version and exit.",
        ),
    ] = False,
) -> None:
    """Beat & Sample Library CLI."""


def _render_tracks_table(tracks: list[Track], title: str = "Tracks") -> None:
    table = Table(title=title, show_lines=False, header_style="bold cyan")
    table.add_column("ID", justify="right", style="dim", width=5)
    table.add_column("Title", style="bold white", overflow="fold")
    table.add_column("BPM", justify="right", style="green")
    table.add_column("Key", style="magenta")
    table.add_column("Mood", style="yellow")
    table.add_column("Energy", justify="right", style="blue")
    table.add_column("Tags", style="dim")

    for t in tracks:
        table.add_row(
            str(t.id),
            t.title,
            f"{t.bpm:.1f}" if t.bpm is not None else "-",
            t.musical_key or "-",
            t.mood or "-",
            f"{t.energy:.2f}" if t.energy is not None else "-",
            ", ".join(t.tags[:4]),
        )
    console.print(table)


@app.command()
def scan(
    directory: Annotated[Path, typer.Argument(help="Directory to scan recursively for audio.")],
    db_path: Annotated[Path | None, typer.Option("--db", help="Path to SQLite database.")] = None,
    use_llm: Annotated[
        bool, typer.Option("--llm/--no-llm", help="Use configured LLM for mood/tag refinement.")
    ] = False,
) -> None:
    """Recursively scan a directory, run DSP analysis, and index tracks."""

    async def _run() -> None:
        settings = Settings.from_env(db_path=db_path)
        async with Database(settings.db_path) as db:
            service = LibraryService(db, settings)
            result = await service.scan_directory(directory, use_llm=use_llm)

        summary = (
            f"[bold]Directory:[/bold] {result.directory}\n"
            f"[bold]Scanned:[/bold] {result.scanned_files}\n"
            f"[bold]Added/Updated:[/bold] [green]{result.added_or_updated}[/green]\n"
            f"[bold]Skipped (unchanged):[/bold] {result.skipped_unchanged}\n"
            f"[bold]Failed:[/bold] {len(result.failed_files)}"
        )
        console.print(Panel(summary, title="Library Scan Complete", border_style="cyan"))
        for err in result.failed_files:
            console.print(f"[red]Error:[/red] {err}")

    try:
        asyncio.run(_run())
    except (FileNotFoundError, PathSecurityError) as exc:
        console.print(f"[red]Scan failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def analyze(
    audio_file: Annotated[Path, typer.Argument(help="Audio file to analyze.")],
    save: Annotated[bool, typer.Option("--save/--no-save", help="Save track to DB.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Path to SQLite database.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON output.")] = False,
) -> None:
    """Analyze a single audio file for BPM, musical key, mood, and energy."""

    async def _run() -> None:
        settings = Settings.from_env(db_path=db_path)
        result = await analyze_audio(audio_file, settings=settings)

        if save:
            async with Database(settings.db_path) as db:
                service = LibraryService(db, settings)
                await service.upsert_analysis(result)

        if as_json:
            console.print_json(json.dumps(asdict(result)))
            return

        bpm_text = f"{result.bpm:.2f} (conf {result.bpm_confidence:.2f})" if result.bpm else "N/A"
        key_text = (
            f"{result.musical_key} (conf {result.key_confidence:.2f})"
            if result.musical_key
            else "N/A"
        )
        dur_text = f"{result.duration_seconds:.2f}s" if result.duration_seconds else "N/A"
        details = (
            f"[bold]Title:[/bold] {result.title}\n"
            f"[bold]Source:[/bold] {result.analysis_source}\n"
            f"[bold]BPM:[/bold] {bpm_text}\n"
            f"[bold]Key:[/bold] {key_text}\n"
            f"[bold]Mood:[/bold] {result.mood}\n"
            f"[bold]Energy:[/bold] {result.energy:.3f} | "
            f"[bold]Centroid:[/bold] {result.spectral_centroid_hz:.1f} Hz\n"
            f"[bold]Duration:[/bold] {dur_text}\n"
            f"[bold]Tags:[/bold] {', '.join(result.tags)}"
        )
        console.print(Panel(details, title="Audio Analysis", border_style="green"))

    try:
        asyncio.run(_run())
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]Analysis failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def search(
    bpm_min: Annotated[float | None, typer.Option("--bpm-min", help="Minimum BPM.")] = None,
    bpm_max: Annotated[float | None, typer.Option("--bpm-max", help="Maximum BPM.")] = None,
    key: Annotated[
        str | None, typer.Option("--key", help="Musical key (e.g. 'A minor', 'Am').")
    ] = None,
    mood: Annotated[str | None, typer.Option("--mood", help="Mood filter.")] = None,
    tag: Annotated[str | None, typer.Option("--tag", help="Tag filter.")] = None,
    query: Annotated[str | None, typer.Option("--query", "-q", help="Free-text query.")] = None,
    limit: Annotated[int, typer.Option("--limit", help="Maximum rows returned.")] = 50,
    db_path: Annotated[Path | None, typer.Option("--db", help="Path to SQLite database.")] = None,
) -> None:
    """Search and filter tracks in the indexed library."""

    async def _run() -> None:
        settings = Settings.from_env(db_path=db_path)
        async with Database(settings.db_path) as db:
            service = LibraryService(db, settings)
            tracks = await service.search_tracks(
                bpm_min=bpm_min,
                bpm_max=bpm_max,
                key=key,
                mood=mood,
                tag=tag,
                query=query,
                limit=limit,
            )

        if not tracks:
            console.print("[yellow]No matching tracks found.[/yellow]")
            return
        _render_tracks_table(tracks, title=f"Search Results ({len(tracks)})")

    asyncio.run(_run())


@playlist_app.command("create")
def playlist_create(
    name: Annotated[str, typer.Argument(help="Unique playlist name.")],
    description: Annotated[str, typer.Option("--description", "-d", help="Description.")] = "",
    db_path: Annotated[Path | None, typer.Option("--db", help="Path to SQLite database.")] = None,
) -> None:
    """Create a new playlist."""

    async def _run() -> None:
        settings = Settings.from_env(db_path=db_path)
        async with Database(settings.db_path) as db:
            service = LibraryService(db, settings)
            playlist = await service.create_playlist(name, description=description)
        console.print(
            f"[green]Created playlist[/green] #{playlist.id}: [bold]{playlist.name}[/bold]"
        )

    try:
        asyncio.run(_run())
    except (PlaylistExistsError, ValueError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@playlist_app.command("add")
def playlist_add(
    name: Annotated[str, typer.Argument(help="Playlist name or ID.")],
    track_id: Annotated[int, typer.Argument(help="Track ID to add.")],
    position: Annotated[int | None, typer.Option("--position", help="Optional position.")] = None,
    db_path: Annotated[Path | None, typer.Option("--db", help="Path to SQLite database.")] = None,
) -> None:
    """Add an indexed track to a playlist."""

    async def _run() -> None:
        settings = Settings.from_env(db_path=db_path)
        async with Database(settings.db_path) as db:
            service = LibraryService(db, settings)
            updated = await service.add_track_to_playlist(name, track_id, position=position)
        console.print(
            f"[green]Added track #{track_id}[/green] to playlist "
            f"[bold]{updated.playlist.name}[/bold] ({len(updated.tracks)} tracks)."
        )

    try:
        asyncio.run(_run())
    except NotFoundError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@playlist_app.command("list")
def playlist_list(
    name: Annotated[str | None, typer.Argument(help="Optional playlist name to inspect.")] = None,
    db_path: Annotated[Path | None, typer.Option("--db", help="Path to SQLite database.")] = None,
) -> None:
    """List all playlists or show tracks inside a specific playlist."""

    async def _run() -> None:
        settings = Settings.from_env(db_path=db_path)
        async with Database(settings.db_path) as db:
            service = LibraryService(db, settings)
            if name is not None:
                data = await service.get_playlist(name=name)
                if data is None:
                    raise NotFoundError(f"Playlist '{name}' not found.")
                _render_tracks_table(
                    data.tracks,
                    title=f"Playlist: {data.playlist.name} ({len(data.tracks)} tracks)",
                )
                return

            playlists = await service.list_playlists()
            if not playlists:
                console.print("[yellow]No playlists created yet.[/yellow]")
                return
            table = Table(title="Playlists", header_style="bold cyan")
            table.add_column("ID", justify="right", style="dim", width=5)
            table.add_column("Name", style="bold white")
            table.add_column("Tracks", justify="right", style="green")
            table.add_column("Description", style="dim")
            for p in playlists:
                table.add_row(str(p.id), p.name, str(p.track_count), p.description)
            console.print(table)

    try:
        asyncio.run(_run())
    except NotFoundError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@playlist_app.command("export")
def playlist_export(
    name: Annotated[str, typer.Argument(help="Playlist name or ID to export.")],
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Destination .m3u file path.")
    ] = None,
    db_path: Annotated[Path | None, typer.Option("--db", help="Path to SQLite database.")] = None,
) -> None:
    """Export a playlist in M3U format."""

    async def _run() -> None:
        settings = Settings.from_env(db_path=db_path)
        async with Database(settings.db_path) as db:
            service = LibraryService(db, settings)
            m3u_text = await service.export_playlist_m3u(name, output_path=output)

        if output is not None:
            console.print(f"[green]Exported M3U playlist[/green] to {output.resolve()}")
        else:
            typer.echo(m3u_text, nl=False)

    try:
        asyncio.run(_run())
    except NotFoundError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def serve(
    host: Annotated[str | None, typer.Option("--host", help="Bind host.")] = None,
    port: Annotated[int | None, typer.Option("--port", help="Bind port.")] = None,
    db_path: Annotated[Path | None, typer.Option("--db", help="Path to SQLite database.")] = None,
    reload: Annotated[bool, typer.Option("--reload", help="Enable auto-reload.")] = False,
) -> None:
    """Launch the FastAPI dark-mode Beat & Sample Library Dashboard."""
    import os

    settings = Settings.from_env(db_path=db_path)
    if db_path is not None:
        os.environ["BEAT_MANAGER_DB_PATH"] = str(db_path)

    bind_host = host or settings.host
    bind_port = port or settings.port
    console.print(
        f"[cyan]Starting Beat & Sample Dashboard[/cyan] at http://{bind_host}:{bind_port}"
    )
    uvicorn.run("beat_manager.web:app", host=bind_host, port=bind_port, reload=reload)
