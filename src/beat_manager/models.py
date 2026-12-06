"""Domain dataclasses for audio analysis, tracks, and playlists."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    """Audio analysis output produced by the DSP + metadata pipeline."""

    file_path: str
    title: str
    bpm: float | None
    bpm_confidence: float
    musical_key: str | None
    key_confidence: float
    mood: str
    energy: float
    spectral_centroid_hz: float
    duration_seconds: float | None
    tags: tuple[str, ...]
    sha256: str
    analysis_source: str


@dataclass(frozen=True, slots=True)
class Track:
    """Persisted audio track record."""

    id: int
    file_path: str
    title: str
    bpm: float | None
    musical_key: str | None
    mood: str | None
    energy: float | None
    duration_seconds: float | None
    tags: list[str]
    sha256: str
    created_at: str


@dataclass(frozen=True, slots=True)
class Playlist:
    """Persisted playlist metadata."""

    id: int
    name: str
    description: str
    created_at: str
    track_count: int = 0


@dataclass(frozen=True, slots=True)
class PlaylistWithTracks:
    """Playlist with ordered tracks."""

    playlist: Playlist
    tracks: list[Track] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ScanResult:
    """Summary of a directory scan run."""

    directory: str
    scanned_files: int
    added_or_updated: int
    skipped_unchanged: int
    failed_files: list[str] = field(default_factory=list)
