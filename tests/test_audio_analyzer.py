"""Tests for pure-NumPy DSP audio analysis and filename hint parsing."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from beat_manager.services.audio_analyzer import (
    VALID_MOODS,
    analyze_audio,
    classify_mood,
    parse_filename_hints,
    read_wav_mono,
)


def _write_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int = 44100) -> Path:
    """Write normalized mono float64 samples to a 16-bit PCM WAV file."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def _make_chord_signal(
    freqs_hz: list[float], duration_s: float = 3.0, sample_rate: int = 44100
) -> np.ndarray:
    t = np.linspace(0.0, duration_s, int(sample_rate * duration_s), endpoint=False)
    signal = np.zeros_like(t)
    for freq in freqs_hz:
        signal += np.sin(2.0 * np.pi * freq * t)
    signal /= max(1.0, float(np.max(np.abs(signal)))) * 1.25
    return signal


def _make_click_pulse(bpm: float, duration_s: float = 6.0, sample_rate: int = 44100) -> np.ndarray:
    total_samples = int(sample_rate * duration_s)
    signal = np.zeros(total_samples, dtype=np.float64)
    beat_interval = 60.0 / bpm
    click_len = int(0.03 * sample_rate)
    t_click = np.linspace(0.0, 0.03, click_len, endpoint=False)
    envelope = np.exp(-t_click * 140.0)
    click_wave = 0.85 * envelope * np.sin(2.0 * np.pi * 1000.0 * t_click)

    beat_time = 0.1
    while beat_time + 0.04 < duration_s:
        start = int(round(beat_time * sample_rate))
        end = min(total_samples, start + click_len)
        signal[start:end] += click_wave[: end - start]
        beat_time += beat_interval
    return signal


@pytest.mark.asyncio
async def test_detect_a_minor_chord_wav(tmp_path: Path) -> None:
    """Synthesize an A minor chord WAV and verify Krumhansl-Schmuckler key detection."""
    # A3 (220 Hz), C4 (261.63 Hz), E4 (329.63 Hz), A4 (440 Hz)
    chord = _make_chord_signal([220.0, 261.6256, 329.6276, 440.0], duration_s=3.0)
    wav_path = _write_pcm16_wav(tmp_path / "synth_chord.wav", chord)

    result = await analyze_audio(wav_path)
    assert result.analysis_source == "dsp_wav"
    assert result.musical_key == "A minor"
    assert result.key_confidence > 0.5
    assert result.duration_seconds == pytest.approx(3.0, abs=0.05)


@pytest.mark.asyncio
async def test_detect_c_major_chord_wav(tmp_path: Path) -> None:
    """Synthesize a C major chord WAV and verify key detection."""
    # C4 (261.63 Hz), E4 (329.63 Hz), G4 (392.00 Hz), C5 (523.25 Hz)
    chord = _make_chord_signal([261.6256, 329.6276, 391.9954, 523.2511], duration_s=3.0)
    wav_path = _write_pcm16_wav(tmp_path / "c_maj_chord.wav", chord)

    result = await analyze_audio(wav_path)
    assert result.musical_key == "C major"
    assert result.key_confidence > 0.5


@pytest.mark.asyncio
async def test_estimate_120_bpm_click_pulse_wav(tmp_path: Path) -> None:
    """Synthesize a 120-BPM click-pulse WAV and verify accurate BPM estimation."""
    pulse = _make_click_pulse(120.0, duration_s=6.0)
    wav_path = _write_pcm16_wav(tmp_path / "pulse_test.wav", pulse)

    result = await analyze_audio(wav_path)
    assert result.bpm is not None
    assert 118.0 <= result.bpm <= 122.0
    assert result.bpm_confidence > 0.4


@pytest.mark.asyncio
async def test_estimate_95_bpm_click_pulse_wav(tmp_path: Path) -> None:
    """Synthesize a 95-BPM click-pulse WAV and verify tempo estimation without halving."""
    pulse = _make_click_pulse(95.0, duration_s=7.0)
    wav_path = _write_pcm16_wav(tmp_path / "groove_95.wav", pulse)

    result = await analyze_audio(wav_path)
    assert result.bpm is not None
    assert 93.0 <= result.bpm <= 97.0


def test_read_wav_mono_bit_depths_and_stereo(tmp_path: Path) -> None:
    """Verify 8-bit, 24-bit, 32-bit, and stereo PCM WAV decoding."""
    sr = 22050
    t = np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False)
    mono = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)

    # 8-bit unsigned stereo
    p8 = tmp_path / "stereo_8bit.wav"
    stereo = np.column_stack([mono, -mono])
    u8 = np.clip((stereo * 127.0) + 128.0, 0, 255).astype(np.uint8)
    with wave.open(str(p8), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(1)
        wf.setframerate(sr)
        wf.writeframes(u8.tobytes())
    decoded_8, decoded_sr = read_wav_mono(p8)
    assert decoded_sr == sr
    assert len(decoded_8) == len(mono)
    # Opposite-phase L/R averages near 0
    assert float(np.max(np.abs(decoded_8))) < 0.05

    # 24-bit signed mono
    p24 = tmp_path / "mono_24bit.wav"
    i24 = (np.clip(mono, -1.0, 1.0) * 8388607.0).astype("<i4")
    raw_bytes = i24.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(str(p24), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(3)
        wf.setframerate(sr)
        wf.writeframes(raw_bytes)
    decoded_24, _ = read_wav_mono(p24)
    assert np.allclose(decoded_24, mono, atol=1e-4)

    # 32-bit signed mono
    p32 = tmp_path / "mono_32bit.wav"
    i32 = (np.clip(mono, -1.0, 1.0) * 2147483647.0).astype("<i4")
    with wave.open(str(p32), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(4)
        wf.setframerate(sr)
        wf.writeframes(i32.tobytes())
    decoded_32, _ = read_wav_mono(p32)
    assert np.allclose(decoded_32, mono, atol=1e-6)


@pytest.mark.asyncio
async def test_filename_hints_and_mood_classification(tmp_path: Path) -> None:
    """Verify filename hint parsing for non-WAV formats and mood categories."""
    mp3_path = tmp_path / "140bpm_F#m_dark_trap_loop.mp3"
    mp3_path.write_bytes(b"ID3-placeholder-audio-bytes")

    hints = parse_filename_hints(mp3_path)
    assert hints.bpm == 140.0
    assert hints.musical_key == "F# minor"
    assert "dark" in hints.tags

    result = await analyze_audio(mp3_path)
    assert result.analysis_source == "filename_hints"
    assert result.bpm == 140.0
    assert result.musical_key == "F# minor"
    assert result.mood == "Dark"

    mood_amb, _ = classify_mood(energy=0.1, centroid_hz=900.0, musical_key="C major", bpm=None)
    assert mood_amb == "Ambient"
    mood_up, _ = classify_mood(energy=0.75, centroid_hz=2400.0, musical_key="C major", bpm=128.0)
    assert mood_up == "Uplifting"
    assert mood_up in VALID_MOODS
