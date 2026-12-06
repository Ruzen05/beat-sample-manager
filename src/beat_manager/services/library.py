"""Library scanning, safe path resolution, search, playlist CRUD, and M3U export."""

from __future__ import annotations

import json
import re
from pathlib import Path

import aiosqlite

from beat_manager.config import Settings
from beat_manager.db import Database, utc_now_iso
from beat_manager.models import AnalysisResult, Playlist, PlaylistWithTracks, ScanResult, Track
from beat_manager.services.audio_analyzer import ENHARMONIC_FLATS, analyze_audio

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".wav", ".mp3", ".flac", ".ogg", ".aiff"})

_SHORT_KEY_RE = re.compile(r"(?i)^([A-G][#b]?)\s*(maj(?:or)?|min(?:or)?|m)$")


class PathSecurityError(ValueError):
    """Raised when a path resolves outside the permitted root directory."""


class PlaylistExistsError(ValueError):
    """Raised when attempting to create a playlist with a duplicate name."""


class NotFoundError(LookupError):
    """Raised when a requested track or playlist does not exist."""


def safe_resolve_within(base_dir: Path, target_path: Path) -> Path:
    """Resolve `target_path` and verify it stays strictly within `base_dir`."""
    resolved_base = base_dir.resolve()
    candidate = target_path if target_path.is_absolute() else resolved_base / target_path
    resolved_target = candidate.resolve()
    if not resolved_target.is_relative_to(resolved_base):
        raise PathSecurityError(
            f"Path '{target_path}' resolves outside allowed directory '{resolved_base}'."
        )
    return resolved_target


def _normalize_key_filter(raw_key: str) -> str:
    """Normalize shorthand key filters like `Am` or `Bbmin` to `A minor` / `A# minor`."""
    cleaned = raw_key.strip()
    match = _SHORT_KEY_RE.match(cleaned)
    if not match:
        return cleaned
    note = match.group(1)
    upper_note = note[0].upper() + (note[1:] if len(note) > 1 else "")
    normalized_note = ENHARMONIC_FLATS.get(upper_note.upper(), upper_note)
    quality = match.group(2).lower()
    mode = "minor" if quality in {"m", "min", "minor"} else "major"
    return f"{normalized_note} {mode}"


def _row_to_track(row: aiosqlite.Row) -> Track:
    """Convert an `aiosqlite.Row` into a `Track` dataclass."""
    raw_tags = row["tags_json"]
    try:
        tags = [str(item) for item in json.loads(raw_tags)] if raw_tags else []
    except json.JSONDecodeError:
        tags = []

    return Track(
        id=int(row["id"]),
        file_path=str(row["file_path"]),
        title=str(row["title"]),
        bpm=float(row["bpm"]) if row["bpm"] is not None else None,
        musical_key=str(row["musical_key"]) if row["musical_key"] is not None else None,
        mood=str(row["mood"]) if row["mood"] is not None else None,
        energy=float(row["energy"]) if row["energy"] is not None else None,
        duration_seconds=(
            float(row["duration_seconds"]) if row["duration_seconds"] is not None else None
        ),
        tags=tags,
        sha256=str(row["sha256"]),
        created_at=str(row["created_at"]),
    )


def _row_to_playlist(row: aiosqlite.Row) -> Playlist:
    """Convert an `aiosqlite.Row` into a `Playlist` dataclass."""
    keys = row.keys()
    count = int(row["track_count"]) if "track_count" in keys else 0
    return Playlist(
        id=int(row["id"]),
        name=str(row["name"]),
        description=str(row["description"]),
        created_at=str(row["created_at"]),
        track_count=count,
    )


class LibraryService:
    """High-level service managing tracks, directory scanning, playlists, and M3U exports."""

    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings

    async def upsert_analysis(self, result: AnalysisResult) -> Track:
        """Insert or update a track record from an `AnalysisResult`."""
        tags_json = json.dumps(list(result.tags))
        now = utc_now_iso()

        async with self.db.write_transaction() as conn:
            await conn.execute(
                """
                INSERT INTO tracks (
                    file_path, title, bpm, musical_key, mood, energy,
                    duration_seconds, tags_json, sha256, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    title = excluded.title,
                    bpm = excluded.bpm,
                    musical_key = excluded.musical_key,
                    mood = excluded.mood,
                    energy = excluded.energy,
                    duration_seconds = excluded.duration_seconds,
                    tags_json = excluded.tags_json,
                    sha256 = excluded.sha256
                """,
                (
                    result.file_path,
                    result.title,
                    result.bpm,
                    result.musical_key,
                    result.mood,
                    result.energy,
                    result.duration_seconds,
                    tags_json,
                    result.sha256,
                    now,
                ),
            )

        row = await self.db.fetch_one(
            "SELECT * FROM tracks WHERE file_path = ?",
            (result.file_path,),
        )
        assert row is not None
        return _row_to_track(row)

    async def analyze_and_store_file(self, file_path: Path, *, use_llm: bool = False) -> Track:
        """Analyze a single audio file and persist it to the library database."""
        if self.settings.library_root is not None:
            resolved = safe_resolve_within(self.settings.library_root, file_path)
        else:
            resolved = file_path.resolve()

        if resolved.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported audio format '{resolved.suffix}'. "
                f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )

        analysis = await analyze_audio(resolved, settings=self.settings, use_llm=use_llm)
        return await self.upsert_analysis(analysis)

    async def scan_directory(self, directory: Path, *, use_llm: bool = False) -> ScanResult:
        """Recursively scan `directory` for audio files, analyze changes, and index them."""
        if self.settings.library_root is not None:
            scan_root = safe_resolve_within(self.settings.library_root, directory)
        else:
            scan_root = directory.resolve()

        if not scan_root.is_dir():
            raise FileNotFoundError(f"Scan directory does not exist: {scan_root}")

        existing_rows = await self.db.fetch_all("SELECT file_path, sha256 FROM tracks")
        existing_hashes = {str(r["file_path"]): str(r["sha256"]) for r in existing_rows}

        candidates = sorted(
            p
            for p in scan_root.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        scanned_files = len(candidates)
        added_or_updated = 0
        skipped_unchanged = 0
        failed_files: list[str] = []

        for file_path in candidates:
            try:
                safe_path = safe_resolve_within(scan_root, file_path)
                file_key = str(safe_path)
                from beat_manager.services.audio_analyzer import compute_sha256

                current_hash = compute_sha256(safe_path)
                if existing_hashes.get(file_key) == current_hash:
                    skipped_unchanged += 1
                    continue

                analysis = await analyze_audio(safe_path, settings=self.settings, use_llm=use_llm)
                await self.upsert_analysis(analysis)
                added_or_updated += 1
            except Exception as exc:
                failed_files.append(f"{file_path.name}: {exc}")

        return ScanResult(
            directory=str(scan_root),
            scanned_files=scanned_files,
            added_or_updated=added_or_updated,
            skipped_unchanged=skipped_unchanged,
            failed_files=failed_files,
        )

    async def get_track(self, track_id: int) -> Track | None:
        """Fetch a single track by ID."""
        row = await self.db.fetch_one("SELECT * FROM tracks WHERE id = ?", (track_id,))
        return _row_to_track(row) if row is not None else None

    async def count_tracks(self) -> int:
        """Return total number of indexed tracks."""
        row = await self.db.fetch_one("SELECT COUNT(*) AS cnt FROM tracks")
        return int(row["cnt"]) if row is not None else 0

    async def search_tracks(
        self,
        *,
        bpm_min: float | None = None,
        bpm_max: float | None = None,
        key: str | None = None,
        mood: str | None = None,
        tag: str | None = None,
        query: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Track]:
        """Filter and search indexed tracks."""
        clauses: list[str] = []
        params: list[object] = []

        if bpm_min is not None:
            clauses.append("bpm IS NOT NULL AND bpm >= ?")
            params.append(bpm_min)
        if bpm_max is not None:
            clauses.append("bpm IS NOT NULL AND bpm <= ?")
            params.append(bpm_max)
        if key:
            normalized_key = _normalize_key_filter(key)
            clauses.append("LOWER(musical_key) = LOWER(?)")
            params.append(normalized_key)
        if mood:
            clauses.append("LOWER(mood) = LOWER(?)")
            params.append(mood.strip())
        if tag:
            clauses.append(
                "EXISTS (SELECT 1 FROM json_each(tags_json) WHERE LOWER(value) = LOWER(?))"
            )
            params.append(tag.strip())
        if query:
            escaped = query.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            like = f"%{escaped}%"
            clauses.append(
                "(title LIKE ? ESCAPE '\\' OR file_path LIKE ? ESCAPE '\\' "
                "OR mood LIKE ? ESCAPE '\\' OR musical_key LIKE ? ESCAPE '\\' "
                "OR tags_json LIKE ? ESCAPE '\\')"
            )
            params.extend([like, like, like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM tracks
            {where_sql}
            ORDER BY id DESC
            LIMIT ? OFFSET ?
        """
        params.extend([max(1, limit), max(0, offset)])
        rows = await self.db.fetch_all(sql, params)
        return [_row_to_track(row) for row in rows]

    async def create_playlist(self, name: str, description: str = "") -> Playlist:
        """Create a new named playlist."""
        cleaned_name = name.strip()
        if not cleaned_name:
            raise ValueError("Playlist name cannot be empty.")

        now = utc_now_iso()
        try:
            async with self.db.write_transaction() as conn:
                cursor = await conn.execute(
                    "INSERT INTO playlists (name, description, created_at) VALUES (?, ?, ?)",
                    (cleaned_name, description.strip(), now),
                )
                playlist_id = cursor.lastrowid
        except aiosqlite.IntegrityError as exc:
            raise PlaylistExistsError(f"Playlist '{cleaned_name}' already exists.") from exc

        row = await self.db.fetch_one(
            """
            SELECT p.*, 0 AS track_count
            FROM playlists p
            WHERE p.id = ?
            """,
            (playlist_id,),
        )
        assert row is not None
        return _row_to_playlist(row)

    async def list_playlists(self) -> list[Playlist]:
        """List all playlists with their track counts."""
        rows = await self.db.fetch_all(
            """
            SELECT p.*, COUNT(pt.track_id) AS track_count
            FROM playlists p
            LEFT JOIN playlist_tracks pt ON pt.playlist_id = p.id
            GROUP BY p.id
            ORDER BY p.created_at DESC, p.id DESC
            """
        )
        return [_row_to_playlist(row) for row in rows]

    async def get_playlist(
        self,
        *,
        playlist_id: int | None = None,
        name: str | None = None,
    ) -> PlaylistWithTracks | None:
        """Retrieve a playlist and its ordered tracks by ID or name."""
        if playlist_id is None and name is None:
            raise ValueError("Provide either playlist_id or name.")

        if playlist_id is not None:
            p_row = await self.db.fetch_one(
                """
                SELECT p.*, COUNT(pt.track_id) AS track_count
                FROM playlists p
                LEFT JOIN playlist_tracks pt ON pt.playlist_id = p.id
                WHERE p.id = ?
                GROUP BY p.id
                """,
                (playlist_id,),
            )
        else:
            p_row = await self.db.fetch_one(
                """
                SELECT p.*, COUNT(pt.track_id) AS track_count
                FROM playlists p
                LEFT JOIN playlist_tracks pt ON pt.playlist_id = p.id
                WHERE LOWER(p.name) = LOWER(?)
                GROUP BY p.id
                """,
                (str(name).strip(),),
            )

        if p_row is None:
            return None

        playlist = _row_to_playlist(p_row)
        t_rows = await self.db.fetch_all(
            """
            SELECT t.*
            FROM tracks t
            INNER JOIN playlist_tracks pt ON pt.track_id = t.id
            WHERE pt.playlist_id = ?
            ORDER BY pt.position ASC, t.id ASC
            """,
            (playlist.id,),
        )
        return PlaylistWithTracks(playlist=playlist, tracks=[_row_to_track(r) for r in t_rows])

    async def _resolve_playlist(self, playlist_id_or_name: int | str) -> Playlist:
        """Resolve a playlist by integer ID or name, raising NotFoundError if absent."""
        if isinstance(playlist_id_or_name, int) or str(playlist_id_or_name).isdigit():
            result = await self.get_playlist(playlist_id=int(playlist_id_or_name))
        else:
            result = await self.get_playlist(name=str(playlist_id_or_name))
        if result is None:
            raise NotFoundError(f"Playlist '{playlist_id_or_name}' not found.")
        return result.playlist

    async def add_track_to_playlist(
        self,
        playlist_id_or_name: int | str,
        track_id: int,
        *,
        position: int | None = None,
    ) -> PlaylistWithTracks:
        """Add an indexed track to a playlist at the given or next position."""
        playlist = await self._resolve_playlist(playlist_id_or_name)
        track = await self.get_track(track_id)
        if track is None:
            raise NotFoundError(f"Track ID {track_id} not found.")

        async with self.db.write_transaction() as conn:
            if position is None:
                cur = await conn.execute(
                    "SELECT COALESCE(MAX(position), 0) AS max_pos "
                    "FROM playlist_tracks WHERE playlist_id = ?",
                    (playlist.id,),
                )
                max_row = await cur.fetchone()
                next_pos = (int(max_row["max_pos"]) if max_row else 0) + 1
            else:
                next_pos = max(1, position)

            await conn.execute(
                """
                INSERT INTO playlist_tracks (playlist_id, track_id, position)
                VALUES (?, ?, ?)
                ON CONFLICT(playlist_id, track_id) DO UPDATE SET
                    position = excluded.position
                """,
                (playlist.id, track.id, next_pos),
            )

        updated = await self.get_playlist(playlist_id=playlist.id)
        assert updated is not None
        return updated

    async def remove_track_from_playlist(self, playlist_id: int, track_id: int) -> bool:
        """Remove a track from a playlist. Returns True if a row was deleted."""
        async with self.db.write_transaction() as conn:
            cursor = await conn.execute(
                "DELETE FROM playlist_tracks WHERE playlist_id = ? AND track_id = ?",
                (playlist_id, track_id),
            )
            return cursor.rowcount > 0

    async def delete_playlist(self, playlist_id: int) -> bool:
        """Delete a playlist by ID. Returns True if deleted."""
        async with self.db.write_transaction() as conn:
            cursor = await conn.execute("DELETE FROM playlists WHERE id = ?", (playlist_id,))
            return cursor.rowcount > 0

    async def export_playlist_m3u(
        self,
        playlist_id_or_name: int | str,
        output_path: Path | None = None,
    ) -> str:
        """Export a playlist as `#EXTM3U` text and optionally write it to disk."""
        if isinstance(playlist_id_or_name, int) or str(playlist_id_or_name).isdigit():
            data = await self.get_playlist(playlist_id=int(playlist_id_or_name))
        else:
            data = await self.get_playlist(name=str(playlist_id_or_name))

        if data is None:
            raise NotFoundError(f"Playlist '{playlist_id_or_name}' not found.")

        lines: list[str] = ["#EXTM3U", f"#PLAYLIST:{data.playlist.name}"]
        for track in data.tracks:
            duration = int(round(track.duration_seconds)) if track.duration_seconds else -1
            meta_parts: list[str] = []
            if track.bpm is not None:
                meta_parts.append(f"{track.bpm:.1f} BPM")
            if track.musical_key:
                meta_parts.append(track.musical_key)
            suffix = f" [{' - '.join(meta_parts)}]" if meta_parts else ""
            lines.append(f"#EXTINF:{duration},{track.title}{suffix}")
            lines.append(track.file_path)

        m3u_content = "\n".join(lines) + "\n"
        if output_path is not None:
            resolved_out = output_path.expanduser().resolve()
            resolved_out.parent.mkdir(parents=True, exist_ok=True)
            resolved_out.write_text(m3u_content, encoding="utf-8")

        return m3u_content
