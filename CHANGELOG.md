# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-06

### Added
- Pure-NumPy + stdlib `wave` DSP analyzer supporting 8/16/24/32-bit PCM WAV files, BPM estimation (60–180 BPM octave-folded autocorrelation), Krumhansl-Schmuckler 12-bin chromagram key detection, RMS energy & spectral centroid mood classification, and filename hint parsing for non-WAV formats.
- Optional Ollama/OpenAI mood and tag refinement with deterministic fallback.
- Async SQLite persistence layer (`WAL`, `foreign_keys=ON`, `schema_migrations`, write lock) with `tracks`, `playlists`, and `playlist_tracks`.
- Recursive library scanner with `safe_resolve_within` path validation, search filters, playlist CRUD, and `#EXTM3U` export.
- Typer + Rich CLI (`scan`, `analyze`, `search`, `playlist`, `serve`).
- FastAPI dark-mode dashboard and REST API (`/`, `/api/tracks`, `/api/scan`, `/api/playlists`, `/api/playlists/{id}/export.m3u`, `/health`).
