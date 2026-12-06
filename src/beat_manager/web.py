"""FastAPI web API and dark-mode Beat & Sample Library Dashboard."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from beat_manager import __version__
from beat_manager.config import Settings
from beat_manager.db import Database
from beat_manager.services.library import (
    LibraryService,
    NotFoundError,
    PathSecurityError,
    PlaylistExistsError,
)


class ScanRequest(BaseModel):
    """Request body for `POST /api/scan`."""

    directory: str = Field(..., min_length=1, description="Directory path to scan recursively.")
    use_llm: bool = Field(default=False, description="Whether to invoke optional LLM refinement.")


class PlaylistCreateRequest(BaseModel):
    """Request body for `POST /api/playlists`."""

    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)


class PlaylistAddTrackRequest(BaseModel):
    """Request body for `POST /api/playlists/{id}/tracks`."""

    track_id: int = Field(..., ge=1)
    position: int | None = Field(default=None, ge=1)


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Beat &amp; Sample Library Dashboard</title>
  <style>
    :root {
      --bg: #0b0e14;
      --panel: #131823;
      --panel-alt: #192130;
      --border: #253047;
      --text: #e6edf7;
      --muted: #8b9bb4;
      --accent: #38bdf8;
      --accent-2: #a855f7;
      --good: #22c55e;
      --warn: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif;
      background: radial-gradient(circle at top right, #161f33 0%, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
    }
    .container { max-width: 1220px; margin: 0 auto; padding: 28px 20px 60px; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between;
      align-items: center; gap: 16px; margin-bottom: 24px;
    }
    .brand h1 { margin: 0; font-size: 1.65rem; letter-spacing: -0.02em; }
    .brand p { margin: 4px 0 0; color: var(--muted); font-size: 0.92rem; }
    .stats { display: flex; gap: 12px; }
    .stat-pill {
      background: var(--panel); border: 1px solid var(--border);
      padding: 8px 14px; border-radius: 10px; font-size: 0.85rem; color: var(--muted);
    }
    .stat-pill strong { color: var(--accent); font-size: 1rem; margin-right: 4px; }
    .grid { display: grid; grid-template-columns: 2fr 1fr; gap: 18px; margin-bottom: 20px; }
    @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
    .card {
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 14px; padding: 18px; box-shadow: 0 12px 30px rgba(0,0,0,0.28);
    }
    .card h2 {
      margin: 0 0 14px; font-size: 1rem; text-transform: uppercase;
      letter-spacing: 0.06em; color: var(--muted);
    }
    .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    input, select, button {
      background: var(--panel-alt); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 9px 12px; font-size: 0.9rem; outline: none;
    }
    input:focus, select:focus { border-color: var(--accent); }
    button {
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      border: none; font-weight: 600; cursor: pointer; color: #08101c;
      transition: opacity 0.15s ease;
    }
    button:hover { opacity: 0.9; }
    button.secondary {
      background: var(--panel-alt); color: var(--text); border: 1px solid var(--border);
    }
    .status-msg { margin-top: 10px; font-size: 0.85rem; color: var(--muted); min-height: 1.2em; }
    table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
    th, td { padding: 11px 10px; text-align: left; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }
    tr:hover td { background: rgba(56, 189, 248, 0.04); }
    .badge {
      display: inline-block; padding: 3px 8px; border-radius: 999px;
      font-size: 0.76rem; font-weight: 600; background: rgba(56, 189, 248, 0.15);
      color: var(--accent);
    }
    .badge.mood { background: rgba(168, 85, 247, 0.18); color: #d8b4fe; }
    .tag {
      display: inline-block; padding: 2px 6px; margin: 1px 3px 1px 0; border-radius: 6px;
      font-size: 0.74rem; background: var(--panel-alt); color: var(--muted);
      border: 1px solid var(--border);
    }
    .playlist-item {
      display: flex; justify-content: space-between; align-items: center;
      padding: 8px 0; border-bottom: 1px solid var(--border); gap: 8px;
    }
    .playlist-item:last-child { border-bottom: none; }
    a.export-link {
      color: var(--accent); text-decoration: none; font-size: 0.82rem; font-weight: 600;
    }
    a.export-link:hover { text-decoration: underline; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="brand">
        <h1>Beat &amp; Sample Library</h1>
        <p>Pure-NumPy DSP BPM, Krumhansl-Schmuckler Key &amp; Mood Explorer</p>
      </div>
      <div class="stats">
        <div class="stat-pill"><strong id="track-count">0</strong> Tracks</div>
        <div class="stat-pill"><strong id="playlist-count">0</strong> Playlists</div>
      </div>
    </header>

    <div class="grid">
      <div class="card">
        <h2>Scan &amp; Filter Library</h2>
        <div class="row" style="margin-bottom: 12px;">
          <input id="scan-dir" type="text" placeholder="/path/to/samples" style="flex: 1;" />
          <button onclick="scanDirectory()">Scan Folder</button>
        </div>
        <div class="row">
          <input id="f-query" type="text" placeholder="Search title, tag..." style="flex: 1.4;" />
          <input id="f-bpm-min" type="number" placeholder="Min BPM" style="width: 96px;" />
          <input id="f-bpm-max" type="number" placeholder="Max BPM" style="width: 96px;" />
          <input id="f-key" type="text" placeholder="Key (e.g. Am)" style="width: 120px;" />
          <select id="f-mood">
            <option value="">All Moods</option>
            <option value="Dark">Dark</option>
            <option value="Chill">Chill</option>
            <option value="Ambient">Ambient</option>
            <option value="Energetic">Energetic</option>
            <option value="Uplifting">Uplifting</option>
          </select>
          <button class="secondary" onclick="loadTracks()">Filter</button>
        </div>
        <div id="scan-status" class="status-msg"></div>
      </div>

      <div class="card">
        <h2>Playlists &amp; M3U Export</h2>
        <div class="row" style="margin-bottom: 10px;">
          <input id="pl-name" type="text" placeholder="New playlist name" style="flex: 1;" />
          <button onclick="createPlaylist()">Create</button>
        </div>
        <div id="playlists-list"></div>
      </div>
    </div>

    <div class="card">
      <h2>Indexed Tracks</h2>
      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>Title</th>
            <th>BPM</th>
            <th>Key</th>
            <th>Mood</th>
            <th>Energy</th>
            <th>Tags</th>
          </tr>
        </thead>
        <tbody id="tracks-body"></tbody>
      </table>
    </div>
  </div>

  <script>
    async function loadTracks() {
      const params = new URLSearchParams();
      const q = document.getElementById('f-query').value.trim();
      const bMin = document.getElementById('f-bpm-min').value.trim();
      const bMax = document.getElementById('f-bpm-max').value.trim();
      const key = document.getElementById('f-key').value.trim();
      const mood = document.getElementById('f-mood').value;
      if (q) params.set('query', q);
      if (bMin) params.set('bpm_min', bMin);
      if (bMax) params.set('bpm_max', bMax);
      if (key) params.set('key', key);
      if (mood) params.set('mood', mood);

      const res = await fetch('/api/tracks?' + params.toString());
      const data = await res.json();
      document.getElementById('track-count').textContent = data.count;
      const tbody = document.getElementById('tracks-body');
      tbody.innerHTML = data.tracks.map(t => `
        <tr>
          <td>#${t.id}</td>
          <td><strong>${escapeHtml(t.title)}</strong></td>
          <td>${t.bpm !== null ? t.bpm.toFixed(1) : '-'}</td>
          <td>${
            t.musical_key ? `<span class="badge">${escapeHtml(t.musical_key)}</span>` : '-'
          }</td>
          <td>${t.mood ? `<span class="badge mood">${escapeHtml(t.mood)}</span>` : '-'}</td>
          <td>${t.energy !== null ? t.energy.toFixed(2) : '-'}</td>
          <td>${
            (t.tags || []).map(tag => `<span class="tag">${escapeHtml(tag)}</span>`).join('')
          }</td>
        </tr>
      `).join('');
    }

    async function loadPlaylists() {
      const res = await fetch('/api/playlists');
      const data = await res.json();
      document.getElementById('playlist-count').textContent = data.playlists.length;
      const box = document.getElementById('playlists-list');
      if (!data.playlists.length) {
        box.innerHTML = '<div class="status-msg">No playlists yet.</div>';
        return;
      }
      box.innerHTML = data.playlists.map(p => `
        <div class="playlist-item">
          <div>
            <strong>${escapeHtml(p.name)}</strong>
            <span style="color: var(--muted); font-size: 0.8rem;">(${p.track_count} tracks)</span>
          </div>
          <a class="export-link" href="/api/playlists/${p.id}/export.m3u">Export .m3u</a>
        </div>
      `).join('');
    }

    async function scanDirectory() {
      const dir = document.getElementById('scan-dir').value.trim();
      const statusEl = document.getElementById('scan-status');
      if (!dir) { statusEl.textContent = 'Enter a folder path to scan.'; return; }
      statusEl.textContent = 'Scanning audio files...';
      const res = await fetch('/api/scan', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({directory: dir})
      });
      const body = await res.json();
      if (!res.ok) {
        statusEl.textContent = 'Error: ' + (body.detail || 'Scan failed');
        return;
      }
      statusEl.textContent =
        `Scanned ${body.scanned_files} files ` +
        `(${body.added_or_updated} indexed, ${body.skipped_unchanged} unchanged).`;
      await loadTracks();
    }

    async function createPlaylist() {
      const nameInput = document.getElementById('pl-name');
      const name = nameInput.value.trim();
      if (!name) return;
      const res = await fetch('/api/playlists', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({name})
      });
      if (res.ok) {
        nameInput.value = '';
        await loadPlaylists();
      }
    }

    function escapeHtml(str) {
      return String(str).replace(/[&<>"']/g, s => ({
        '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
      }[s]));
    }

    loadTracks();
    loadPlaylists();
  </script>
</body>
</html>
"""


def _get_service(request: Request) -> LibraryService:
    service: LibraryService | None = getattr(request.app.state, "library", None)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Library service is not initialized.",
        )
    return service


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        resolved_settings = settings or Settings.from_env()
        db = Database(resolved_settings.db_path)
        await db.connect()
        fastapi_app.state.settings = resolved_settings
        fastapi_app.state.db = db
        fastapi_app.state.library = LibraryService(db, resolved_settings)
        try:
            yield
        finally:
            await db.close()

    fastapi_app = FastAPI(
        title="Beat & Sample Library Manager",
        version=__version__,
        description="Audio DSP analysis, library search, and M3U playlist API.",
        lifespan=lifespan,
    )

    @fastapi_app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def dashboard() -> HTMLResponse:
        return HTMLResponse(content=_DASHBOARD_HTML)

    @fastapi_app.get("/health")
    async def health(request: Request) -> dict[str, object]:
        service = _get_service(request)
        tracks_count = await service.count_tracks()
        return {
            "status": "ok",
            "database": "ok",
            "version": __version__,
            "tracks_count": tracks_count,
        }

    @fastapi_app.get("/api/tracks")
    async def list_tracks(
        request: Request,
        bpm_min: float | None = Query(default=None),
        bpm_max: float | None = Query(default=None),
        key: str | None = Query(default=None),
        mood: str | None = Query(default=None),
        tag: str | None = Query(default=None),
        query: str | None = Query(default=None),
        q: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, object]:
        service = _get_service(request)
        effective_query = query if query is not None else q
        tracks = await service.search_tracks(
            bpm_min=bpm_min,
            bpm_max=bpm_max,
            key=key,
            mood=mood,
            tag=tag,
            query=effective_query,
            limit=limit,
            offset=offset,
        )
        return {"count": len(tracks), "tracks": [asdict(t) for t in tracks]}

    @fastapi_app.post("/api/scan")
    async def scan_directory(request: Request, payload: ScanRequest) -> dict[str, object]:
        service = _get_service(request)
        try:
            result = await service.scan_directory(
                Path(payload.directory),
                use_llm=payload.use_llm,
            )
        except (FileNotFoundError, PathSecurityError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return asdict(result)

    @fastapi_app.get("/api/playlists")
    async def list_playlists(request: Request) -> dict[str, object]:
        service = _get_service(request)
        playlists = await service.list_playlists()
        return {"playlists": [asdict(p) for p in playlists]}

    @fastapi_app.post("/api/playlists", status_code=status.HTTP_201_CREATED)
    async def create_playlist(
        request: Request, payload: PlaylistCreateRequest
    ) -> dict[str, object]:
        service = _get_service(request)
        try:
            playlist = await service.create_playlist(
                payload.name,
                description=payload.description,
            )
        except PlaylistExistsError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return asdict(playlist)

    @fastapi_app.get("/api/playlists/{playlist_id}")
    async def get_playlist(request: Request, playlist_id: int) -> dict[str, object]:
        service = _get_service(request)
        data = await service.get_playlist(playlist_id=playlist_id)
        if data is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Playlist {playlist_id} not found.",
            )
        return {
            "playlist": asdict(data.playlist),
            "tracks": [asdict(t) for t in data.tracks],
        }

    @fastapi_app.post("/api/playlists/{playlist_id}/tracks")
    async def add_track_to_playlist(
        request: Request,
        playlist_id: int,
        payload: PlaylistAddTrackRequest,
    ) -> dict[str, object]:
        service = _get_service(request)
        try:
            data = await service.add_track_to_playlist(
                playlist_id,
                payload.track_id,
                position=payload.position,
            )
        except NotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return {
            "playlist": asdict(data.playlist),
            "tracks": [asdict(t) for t in data.tracks],
        }

    @fastapi_app.get("/api/playlists/{playlist_id}/export.m3u")
    async def export_playlist_m3u(request: Request, playlist_id: int) -> Response:
        service = _get_service(request)
        data = await service.get_playlist(playlist_id=playlist_id)
        if data is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Playlist {playlist_id} not found.",
            )
        m3u_text = await service.export_playlist_m3u(playlist_id)
        safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", data.playlist.name).strip("_") or "playlist"
        return Response(
            content=m3u_text,
            media_type="audio/x-mpegurl",
            headers={"Content-Disposition": f'attachment; filename="{safe_slug}.m3u"'},
        )

    return fastapi_app


app = create_app()
