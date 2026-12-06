"""Integration tests for the FastAPI web dashboard and REST endpoints."""

from __future__ import annotations

import wave
from pathlib import Path

import httpx
import numpy as np
import pytest

from beat_manager.config import Settings
from beat_manager.web import create_app


def _write_test_wav(path: Path, bpm: float = 120.0) -> Path:
    sr = 44100
    dur = 3.5
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
    sig = 0.15 * (np.sin(2.0 * np.pi * 220.0 * t) + np.sin(2.0 * np.pi * 261.63 * t))
    click_len = int(0.025 * sr)
    t_click = np.linspace(0.0, 0.025, click_len, endpoint=False)
    click = 0.7 * np.exp(-t_click * 140.0) * np.sin(2.0 * np.pi * 1000.0 * t_click)
    pos = 0.05
    while pos + 0.03 < dur:
        idx = int(round(pos * sr))
        end = min(len(sig), idx + click_len)
        sig[idx:end] += click[: end - idx]
        pos += 60.0 / bpm

    pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


@pytest.mark.asyncio
async def test_web_api_end_to_end(tmp_path: Path) -> None:
    """Exercise dashboard HTML, /health, /api/scan, /api/tracks, playlists, and M3U export."""
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    _write_test_wav(samples_dir / "beat_120.wav", bpm=120.0)
    (samples_dir / "135bpm_Gm_synth.mp3").write_bytes(b"mp3-stub")

    settings = Settings(db_path=tmp_path / "web_test.db", library_root=samples_dir)
    app = create_app(settings=settings)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client,
    ):
        # Health & Dashboard
        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"
        assert health_resp.json()["tracks_count"] == 0

        dash_resp = await client.get("/")
        assert dash_resp.status_code == 200
        assert "Beat &amp; Sample Library" in dash_resp.text

        # Path traversal rejection
        bad_scan = await client.post("/api/scan", json={"directory": str(tmp_path)})
        assert bad_scan.status_code == 400

        # Valid scan
        scan_resp = await client.post("/api/scan", json={"directory": str(samples_dir)})
        assert scan_resp.status_code == 200
        scan_body = scan_resp.json()
        assert scan_body["scanned_files"] == 2
        assert scan_body["added_or_updated"] == 2

        # Filter tracks
        tracks_resp = await client.get("/api/tracks", params={"bpm_min": 130, "bpm_max": 140})
        assert tracks_resp.status_code == 200
        assert tracks_resp.json()["count"] == 1
        track_id = tracks_resp.json()["tracks"][0]["id"]

        # Create playlist + duplicate check
        pl_resp = await client.post(
            "/api/playlists",
            json={"name": "Club Ready", "description": "High tempo cuts"},
        )
        assert pl_resp.status_code == 201
        pl_id = pl_resp.json()["id"]

        dup_resp = await client.post("/api/playlists", json={"name": "Club Ready"})
        assert dup_resp.status_code == 409

        # Add track to playlist & export M3U
        add_resp = await client.post(
            f"/api/playlists/{pl_id}/tracks",
            json={"track_id": track_id},
        )
        assert add_resp.status_code == 200
        assert len(add_resp.json()["tracks"]) == 1

        list_resp = await client.get("/api/playlists")
        assert list_resp.status_code == 200
        assert list_resp.json()["playlists"][0]["track_count"] == 1

        m3u_resp = await client.get(f"/api/playlists/{pl_id}/export.m3u")
        assert m3u_resp.status_code == 200
        assert "audio/x-mpegurl" in m3u_resp.headers["content-type"]
        assert "#EXTM3U" in m3u_resp.text
        assert "135bpm_Gm_synth" in m3u_resp.text

        # 404 checks
        assert (await client.get("/api/playlists/9999")).status_code == 404
        assert (await client.get("/api/playlists/9999/export.m3u")).status_code == 404
