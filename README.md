# Beat & Sample Manager

A production-grade Beat & Sample Library Manager powered by a **pure-NumPy DSP audio analyzer** (zero heavy native audio dependencies), **async SQLite** indexing, a **Typer + Rich CLI**, and a **FastAPI dark-mode web dashboard**.

## Key Features

- **Pure-NumPy + stdlib `wave` DSP Analysis**:
  - **PCM WAV Reader** (`8 / 16 / 24 / 32-bit` PCM, automatic stereo-to-mono downmix).
  - **BPM Estimation**: Log-compressed RMS onset-strength envelope + autocorrelation with perceptual tempo prior and octave folding (`60–180 BPM`).
  - **Musical Key Detection**: Windowed FFT 12-bin chromagram correlated against **Krumhansl-Schmuckler** major and minor tonal profiles (e.g., `A minor`, `C major`, `F# minor`) with confidence scoring.
  - **Mood & Energy Classification**: Normalized RMS energy + spectral centroid brightness classifying tracks into `Dark`, `Chill`, `Ambient`, `Energetic`, or `Uplifting`, with optional `Ollama` / `OpenAI` refinement and automatic deterministic fallback.
  - **Filename Hint Parsing**: Clean extraction of BPM (`140bpm`) and key (`Am`, `F#m`, `Bb`) hints for `.mp3`, `.flac`, `.ogg`, and `.aiff` files.
- **Async SQLite Library & Playlists**:
  - `WAL` mode, `foreign_keys=ON`, `schema_migrations`, and `asyncio.Lock` write serialization.
  - Recursive folder scanning with `safe_resolve_within` path-traversal protection and SHA-256 deduplication.
  - Search/filter by BPM range, musical key, mood, tag, or free-text query.
  - Playlist CRUD and `#EXTM3U` export.
- **Typer + Rich CLI & FastAPI Dashboard**:
  - Full CLI (`beat-manager` / `python -m beat_manager`) and dark-mode interactive web UI (`/`).

## Quickstart

### Install with `uv`

```bash
uv sync --python 3.12
uv run beat-manager --help
```

### CLI Usage

```bash
# Analyze a single audio file
uv run beat-manager analyze ./samples/120bpm_Am_loop.wav

# Scan a sample folder recursively into SQLite
uv run beat-manager scan ./samples --db ./beat_library.db

# Search by BPM range, key, mood, or tag
uv run beat-manager search --bpm-min 115 --bpm-max 130 --key "A minor" --mood Dark

# Create a playlist, add tracks, and export M3U
uv run beat-manager playlist create "Late Night Trap" --description "Dark minor loops"
uv run beat-manager playlist add "Late Night Trap" 1
uv run beat-manager playlist list
uv run beat-manager playlist export "Late Night Trap" --output ./late_night.m3u

# Launch the dark-mode Web Dashboard (http://127.0.0.1:8000)
uv run beat-manager serve
```

## Web API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Dark-mode Beat & Sample Library Dashboard |
| `GET` | `/api/tracks` | Filter tracks (`bpm_min`, `bpm_max`, `key`, `mood`, `tag`, `query`) |
| `POST` | `/api/scan` | Recursively scan a directory (`{"directory": "..."}`) |
| `GET` | `/api/playlists` | List all playlists with track counts |
| `POST` | `/api/playlists` | Create a playlist (`{"name": "...", "description": "..."}`) |
| `GET` | `/api/playlists/{id}` | Retrieve playlist metadata and ordered tracks |
| `POST` | `/api/playlists/{id}/tracks` | Add a track (`{"track_id": 1}`) |
| `GET` | `/api/playlists/{id}/export.m3u` | Download playlist as `.m3u` |
| `GET` | `/health` | Health check with database status & track count |

## Configuration

Copy `.env.example` to `.env` to customize paths, server bindings, or optional LLM refinement:

```bash
cp .env.example .env
```

## Docker

```bash
docker compose up --build
```

## Development & Testing

```bash
uv run ruff format --check .
uv run ruff check .
uv run pytest -v
```

## License

MIT License — see [LICENSE](LICENSE).
