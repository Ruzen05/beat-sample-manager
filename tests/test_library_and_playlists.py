"""Tests for async SQLite migrations, library scanning, search, playlists, and M3U export."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from beat_manager.config import Settings
from beat_manager.db import Database
from beat_manager.services.library import (
    LibraryService,
    PathSecurityError,
    PlaylistExistsError,
    safe_resolve_within,
)


def _create_click_and_chord_wav(
    path: Path,
    *,
    bpm: float,
    freqs_hz: list[float],
    duration_s: float = 4.0,
    sample_rate: int = 44100,
) -> Path:
    t = np.linspace(0.0, duration_s, int(sample_rate * duration_s), endpoint=False)
    tone = sum(np.sin(2.0 * np.pi * f * t) for f in freqs_hz) * 0.15
    beat_interval = 60.0 / bpm
    click_len = int(0.025 * sample_rate)
    t_click = np.linspace(0.0, 0.025, click_len, endpoint=False)
    click = 0.7 * np.exp(-t_click * 140.0) * np.sin(2.0 * np.pi * 900.0 * t_click)

    beat_time = 0.05
    while beat_time + 0.03 < duration_s:
        idx = int(round(beat_time * sample_rate))
        end = min(len(tone), idx + click_len)
        tone[idx:end] += click[: end - idx]
        beat_time += beat_interval

    pcm = (np.clip(tone, -1.0, 1.0) * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def test_safe_resolve_within_blocks_traversal(tmp_path: Path) -> None:
    """Verify safe_resolve_within enforces containment within base_dir."""
    root = tmp_path / "samples"
    root.mkdir()
    nested = root / "drums" / "kick.wav"
    nested.parent.mkdir()
    nested.write_bytes(b"")

    resolved = safe_resolve_within(root, Path("drums/kick.wav"))
    assert resolved == nested.resolve()

    with pytest.raises(PathSecurityError):
        safe_resolve_within(root, Path("../outside.wav"))


@pytest.mark.asyncio
async def test_database_pragmas_and_migrations(tmp_path: Path) -> None:
    """Verify WAL mode, foreign keys, and schema_migrations tracking."""
    db_file = tmp_path / "lib.db"
    async with Database(db_file) as db:
        fk_row = await db.fetch_one("PRAGMA foreign_keys;")
        assert fk_row is not None and int(fk_row[0]) == 1

        wal_row = await db.fetch_one("PRAGMA journal_mode;")
        assert wal_row is not None and str(wal_row[0]).lower() == "wal"

        mig_rows = await db.fetch_all("SELECT version FROM schema_migrations")
        assert [str(r["version"]) for r in mig_rows] == ["001_initial.sql"]


@pytest.mark.asyncio
async def test_scan_search_playlists_and_m3u_export(tmp_path: Path) -> None:
    """End-to-end test for scanning, incremental re-scan, searching, playlists, and M3U."""
    sample_dir = tmp_path / "library"
    wav1 = _create_click_and_chord_wav(
        sample_dir / "pack_a" / "midnight_loop.wav",
        bpm=120.0,
        freqs_hz=[220.0, 261.63, 329.63],
    )
    _create_click_and_chord_wav(
        sample_dir / "pack_b" / "sunny_groove.wav",
        bpm=128.0,
        freqs_hz=[261.63, 329.63, 392.00],
    )
    mp3_hint = sample_dir / "140bpm_F#m_dark_hat.mp3"
    mp3_hint.write_bytes(b"fake-mp3-content")

    settings = Settings(db_path=tmp_path / "beat.db", library_root=sample_dir)
    async with Database(settings.db_path) as db:
        service = LibraryService(db, settings)

        first_scan = await service.scan_directory(sample_dir)
        assert first_scan.scanned_files == 3
        assert first_scan.added_or_updated == 3
        assert first_scan.skipped_unchanged == 0
        assert first_scan.failed_files == []

        # Re-scan without edits should skip all 3 files
        second_scan = await service.scan_directory(sample_dir)
        assert second_scan.scanned_files == 3
        assert second_scan.added_or_updated == 0
        assert second_scan.skipped_unchanged == 3

        # Search by BPM range & shorthand key
        bpm_matches = await service.search_tracks(bpm_min=135.0, bpm_max=145.0)
        assert len(bpm_matches) == 1
        assert bpm_matches[0].title == "140bpm_F#m_dark_hat"

        key_matches = await service.search_tracks(key="Am")
        assert any(t.file_path == str(wav1.resolve()) for t in key_matches)

        tag_matches = await service.search_tracks(tag="dark", mood="Dark")
        assert len(tag_matches) >= 1

        # Playlist CRUD + duplicate guard
        pl = await service.create_playlist("Night Set", description="Minor key cuts")
        with pytest.raises(PlaylistExistsError):
            await service.create_playlist("Night Set")

        all_tracks = await service.search_tracks()
        assert len(all_tracks) == 3

        await service.add_track_to_playlist(pl.id, all_tracks[0].id)
        updated = await service.add_track_to_playlist("Night Set", all_tracks[1].id)
        assert len(updated.tracks) == 2

        playlists = await service.list_playlists()
        assert len(playlists) == 1
        assert playlists[0].track_count == 2

        # M3U export
        m3u_out = tmp_path / "exports" / "night_set.m3u"
        m3u_text = await service.export_playlist_m3u(pl.id, output_path=m3u_out)
        assert m3u_text.startswith("#EXTM3U\n#PLAYLIST:Night Set\n")
        assert "#EXTINF:" in m3u_text
        assert all_tracks[0].file_path in m3u_text
        assert m3u_out.read_text(encoding="utf-8") == m3u_text

        # Delete track from playlist & delete playlist
        assert await service.remove_track_from_playlist(pl.id, all_tracks[0].id) is True
        assert await service.delete_playlist(pl.id) is True
        assert await service.get_playlist(playlist_id=pl.id) is None
