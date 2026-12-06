"""Pure-NumPy DSP BPM, Musical Key, Energy & Mood detection plus filename/LLM enrichment."""

from __future__ import annotations

import hashlib
import json
import re
import wave
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from beat_manager.config import Settings
from beat_manager.models import AnalysisResult

PITCH_CLASSES: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)

ENHARMONIC_FLATS: dict[str, str] = {
    "DB": "C#",
    "EB": "D#",
    "GB": "F#",
    "AB": "G#",
    "BB": "A#",
    "CB": "B",
    "FB": "E",
}

# Krumhansl-Schmuckler tonal key profiles
KRUMHANSL_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
KRUMHANSL_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)

VALID_MOODS: tuple[str, ...] = ("Dark", "Chill", "Ambient", "Energetic", "Uplifting")

_BPM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(?:^|[^a-z0-9])(\d{2,3}(?:\.\d+)?)\s*[_-]?bpm(?:$|[^a-z0-9])"),
    re.compile(r"(?i)(?:^|[^a-z0-9])bpm[_-]?\s*(\d{2,3}(?:\.\d+)?)(?:$|[^a-z0-9])"),
)

_KEY_PATTERN = re.compile(
    r"(?i)(?:^|[_\-\s(\[])([A-G][#b]?)\s*[_-]?(maj(?:or)?|min(?:or)?|m)(?:$|[_\-\s)\].])"
)


@dataclass(frozen=True, slots=True)
class FilenameHints:
    """Metadata hints extracted from an audio filename."""

    bpm: float | None = None
    musical_key: str | None = None
    tags: tuple[str, ...] = ()


def compute_sha256(path: Path, chunk_size: int = 65536) -> str:
    """Compute hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    """Read an uncompressed PCM WAV file (8/16/24/32-bit) as normalized mono float64."""
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getcomptype() != "NONE":
            raise ValueError(f"Unsupported compressed WAV format: {wav_file.getcomptype()}")

        n_channels = wav_file.getnchannels()
        sampwidth = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        n_frames = wav_file.getnframes()

        if n_channels < 1 or sample_rate < 1:
            raise ValueError(f"Invalid WAV stream parameters in {path.name}")

        raw_bytes = wav_file.readframes(n_frames)

    if not raw_bytes:
        return np.zeros(0, dtype=np.float64), sample_rate

    if sampwidth == 1:
        data = (np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float64) / 32768.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
        usable = (len(raw_u8) // 3) * 3
        triplets = raw_u8[:usable].reshape(-1, 3).astype(np.int32)
        signed = triplets[:, 0] | (triplets[:, 1] << 8) | (triplets[:, 2] << 16)
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        data = signed.astype(np.float64) / 8388608.0
    elif sampwidth == 4:
        data = np.frombuffer(raw_bytes, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit")

    usable_samples = (len(data) // n_channels) * n_channels
    if usable_samples == 0:
        return np.zeros(0, dtype=np.float64), sample_rate

    reshaped = data[:usable_samples].reshape(-1, n_channels)
    mono = reshaped[:, 0] if n_channels == 1 else reshaped.mean(axis=1)
    return np.clip(mono, -1.0, 1.0), sample_rate


def _fold_bpm(bpm: float, low: float = 60.0, high: float = 180.0) -> float:
    """Fold a tempo estimate into [low, high] BPM by powers of two."""
    if bpm <= 0:
        return bpm
    while bpm < low:
        bpm *= 2.0
    while bpm > high:
        bpm /= 2.0
    return bpm


def estimate_bpm(samples: np.ndarray, sample_rate: int) -> tuple[float | None, float]:
    """Estimate tempo in BPM (60-180 octave-folded) via onset envelope + autocorrelation."""
    if len(samples) < int(sample_rate * 0.8) or float(np.max(np.abs(samples))) < 1e-6:
        return None, 0.0

    hop_size = max(64, int(round(sample_rate * 0.01)))  # ~10 ms frames
    frame_size = hop_size * 4
    if len(samples) <= frame_size:
        return None, 0.0

    frames = np.lib.stride_tricks.sliding_window_view(samples, frame_size)[::hop_size]
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
    log_energy = np.log1p(100.0 * frame_rms)

    onset = np.maximum(0.0, np.diff(log_energy, prepend=log_energy[0]))
    if float(np.std(onset)) < 1e-8:
        return None, 0.0

    fps = sample_rate / float(hop_size)
    onset_centered = onset - np.mean(onset)
    energy_norm = float(np.sum(onset_centered * onset_centered))
    if energy_norm <= 1e-12:
        return None, 0.0

    acf_full = np.correlate(onset_centered, onset_centered, mode="full")
    acf = acf_full[len(onset_centered) - 1 :] / energy_norm

    min_bpm_search = 45.0
    max_bpm_search = 220.0
    min_lag = max(2, int(np.floor(60.0 * fps / max_bpm_search)))
    max_lag = min(len(acf) - 2, int(np.ceil(60.0 * fps / min_bpm_search)))
    if max_lag <= min_lag:
        return None, 0.0

    lags = np.arange(min_lag, max_lag + 1)
    candidate_bpms = 60.0 * fps / lags
    raw_scores = acf[lags]

    # Perceptual tempo prior centered around 120 BPM avoids subharmonic halving on steady pulses
    tempo_prior = np.exp(-0.5 * (np.log2(candidate_bpms / 120.0) / 0.70) ** 2)
    weighted_scores = np.maximum(0.0, raw_scores) * tempo_prior

    best_rel_idx = int(np.argmax(weighted_scores))
    best_lag = int(lags[best_rel_idx])
    raw_conf = float(np.clip(raw_scores[best_rel_idx], 0.0, 1.0))

    if raw_conf < 0.08:
        return None, round(raw_conf, 3)

    # Parabolic interpolation around peak lag for sub-frame precision
    if 0 < best_lag < len(acf) - 1:
        y0, y1, y2 = float(acf[best_lag - 1]), float(acf[best_lag]), float(acf[best_lag + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            shift = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            refined_lag = best_lag + shift
        else:
            refined_lag = float(best_lag)
    else:
        refined_lag = float(best_lag)

    bpm = _fold_bpm(60.0 * fps / refined_lag, low=60.0, high=180.0)
    return round(bpm, 2), round(raw_conf, 3)


def _pearson_corr(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute Pearson correlation coefficient between two 1D vectors."""
    a_c = vec_a - np.mean(vec_a)
    b_c = vec_b - np.mean(vec_b)
    denom = float(np.linalg.norm(a_c) * np.linalg.norm(b_c))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a_c, b_c) / denom)


def detect_musical_key(samples: np.ndarray, sample_rate: int) -> tuple[str | None, float]:
    """Detect musical key via 12-bin FFT chromagram and Krumhansl-Schmuckler profiles."""
    if len(samples) < 512 or float(np.max(np.abs(samples))) < 1e-6:
        return None, 0.0

    win_len = min(4096, len(samples))
    fft_len = max(8192, 1 << (win_len - 1).bit_length())
    hop_len = max(512, win_len // 2)

    if len(samples) == win_len:
        frames = samples[np.newaxis, :]
    else:
        frames = np.lib.stride_tricks.sliding_window_view(samples, win_len)[::hop_len]

    if len(frames) > 120:
        indices = np.linspace(0, len(frames) - 1, 120, dtype=int)
        frames = frames[indices]

    window = np.hanning(win_len)
    windowed = frames * window[np.newaxis, :]
    spectrum = np.abs(np.fft.rfft(windowed, n=fft_len, axis=1)).mean(axis=0)

    freqs = np.fft.rfftfreq(fft_len, d=1.0 / sample_rate)
    valid_mask = (freqs >= 55.0) & (freqs <= 4000.0)
    valid_freqs = freqs[valid_mask]
    valid_mags = spectrum[valid_mask]

    if len(valid_freqs) == 0 or float(np.sum(valid_mags)) <= 1e-12:
        return None, 0.0

    midi_notes = 69.0 + 12.0 * np.log2(valid_freqs / 440.0)
    pitch_classes = np.round(midi_notes).astype(int) % 12
    chroma = np.bincount(pitch_classes, weights=valid_mags * valid_mags, minlength=12).astype(
        np.float64
    )

    chroma_sum = float(np.sum(chroma))
    if chroma_sum <= 1e-12:
        return None, 0.0
    chroma /= chroma_sum

    best_key: str | None = None
    best_corr = -1.0

    for root_idx, note_name in enumerate(PITCH_CLASSES):
        major_profile = np.roll(KRUMHANSL_MAJOR, root_idx)
        major_corr = _pearson_corr(chroma, major_profile)
        if major_corr > best_corr:
            best_corr = major_corr
            best_key = f"{note_name} major"

        minor_profile = np.roll(KRUMHANSL_MINOR, root_idx)
        minor_corr = _pearson_corr(chroma, minor_profile)
        if minor_corr > best_corr:
            best_corr = minor_corr
            best_key = f"{note_name} minor"

    confidence = float(np.clip(best_corr, 0.0, 1.0))
    return best_key, round(confidence, 3)


def compute_energy_and_brightness(samples: np.ndarray, sample_rate: int) -> tuple[float, float]:
    """Compute normalized RMS energy in [0, 1] and spectral centroid in Hz."""
    if len(samples) == 0 or float(np.max(np.abs(samples))) < 1e-8:
        return 0.0, 0.0

    rms = float(np.sqrt(np.mean(samples * samples)))
    normalized_energy = float(np.clip(rms / 0.35, 0.0, 1.0))

    win_len = min(4096, len(samples))
    window = np.hanning(win_len)
    if len(samples) == win_len:
        frames = samples[np.newaxis, :]
    else:
        hop = max(512, win_len // 2)
        frames = np.lib.stride_tricks.sliding_window_view(samples, win_len)[::hop]
        if len(frames) > 120:
            frames = frames[np.linspace(0, len(frames) - 1, 120, dtype=int)]

    mag = np.abs(np.fft.rfft(frames * window[np.newaxis, :], axis=1)).mean(axis=0)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / sample_rate)
    mag_sum = float(np.sum(mag))
    centroid_hz = float(np.sum(freqs * mag) / mag_sum) if mag_sum > 1e-12 else 0.0

    return round(normalized_energy, 4), round(centroid_hz, 2)


def classify_mood(
    energy: float,
    centroid_hz: float,
    musical_key: str | None,
    bpm: float | None,
) -> tuple[str, list[str]]:
    """Deterministically classify mood and generate descriptive audio tags."""
    is_minor = musical_key is not None and "minor" in musical_key.lower()
    is_major = musical_key is not None and "major" in musical_key.lower()

    if energy < 0.22 and (centroid_hz < 1800.0 or bpm is None):
        mood = "Dark" if (is_minor and centroid_hz < 700.0) else "Ambient"
    elif energy >= 0.55:
        if is_major and centroid_hz >= 1400.0:
            mood = "Uplifting"
        elif is_minor and centroid_hz < 1200.0:
            mood = "Dark"
        else:
            mood = "Energetic"
    else:
        if is_minor and centroid_hz < 1300.0:
            mood = "Dark"
        elif is_major and centroid_hz >= 1600.0 and (bpm is not None and bpm >= 110.0):
            mood = "Uplifting"
        else:
            mood = "Chill"

    tags: list[str] = [mood.lower()]
    if bpm is not None:
        if bpm >= 130.0:
            tags.append("uptempo")
        elif bpm >= 100.0:
            tags.append("midtempo")
        else:
            tags.append("downtempo")
    if is_minor:
        tags.append("minor")
    elif is_major:
        tags.append("major")
    if centroid_hz > 0.0:
        tags.append("bright" if centroid_hz >= 1800.0 else "warm")
    if energy >= 0.6:
        tags.append("high-energy")

    # Deduplicate while preserving order
    unique_tags = list(dict.fromkeys(tags))
    return mood, unique_tags


def _normalize_key_token(note: str, quality: str) -> str:
    """Normalize key tokens like `Bb` + `m` into `A# minor`."""
    upper = note[0].upper() + (note[1:] if len(note) > 1 else "")
    normalized_note = ENHARMONIC_FLATS.get(upper.upper(), upper)
    q = quality.lower()
    mode = "minor" if q in {"m", "min", "minor"} else "major"
    return f"{normalized_note} {mode}"


def parse_filename_hints(path: Path) -> FilenameHints:
    """Extract BPM, musical key, and descriptive tags from a filename."""
    stem = path.stem
    detected_bpm: float | None = None
    for pattern in _BPM_PATTERNS:
        match = pattern.search(stem)
        if match:
            candidate = float(match.group(1))
            if 40.0 <= candidate <= 240.0:
                detected_bpm = round(candidate, 2)
                break

    detected_key: str | None = None
    key_match = _KEY_PATTERN.search(stem)
    if key_match:
        detected_key = _normalize_key_token(key_match.group(1), key_match.group(2))

    lower_stem = stem.lower()
    hint_words = [
        word
        for word in ("dark", "chill", "ambient", "energetic", "uplifting", "trap", "lofi", "house")
        if word in lower_stem
    ]
    return FilenameHints(bpm=detected_bpm, musical_key=detected_key, tags=tuple(hint_words))


async def _refine_mood_and_tags_llm(
    *,
    title: str,
    bpm: float | None,
    musical_key: str | None,
    mood: str,
    energy: float,
    tags: list[str],
    settings: Settings,
) -> tuple[str, list[str]]:
    """Optionally refine mood & tags via Ollama or OpenAI with deterministic fallback."""
    provider = settings.llm_provider
    if provider == "none":
        return mood, tags

    prompt = (
        "Classify this audio sample into one mood from "
        f"{list(VALID_MOODS)} and suggest up to 4 concise lowercase tags.\n"
        f"Title: {title}\nBPM: {bpm}\nKey: {musical_key}\n"
        f"Energy: {energy:.2f}\nInitial mood: {mood}\nInitial tags: {tags}\n"
        'Respond strictly as JSON: {"mood": "...", "tags": ["..."]}.'
    )

    try:
        async with httpx.AsyncClient(timeout=settings.llm_timeout_seconds) as client:
            if provider == "ollama":
                resp = await client.post(
                    f"{settings.ollama_url.rstrip('/')}/api/generate",
                    json={
                        "model": settings.ollama_model,
                        "prompt": prompt,
                        "stream": False,
                        "format": "json",
                    },
                )
                resp.raise_for_status()
                raw_text = resp.json().get("response", "")
            elif provider == "openai" and settings.openai_api_key:
                resp = await client.post(
                    f"{settings.openai_base_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                    json={
                        "model": settings.openai_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "response_format": {"type": "json_object"},
                    },
                )
                resp.raise_for_status()
                raw_text = resp.json()["choices"][0]["message"]["content"]
            else:
                return mood, tags

        parsed = json.loads(raw_text)
        candidate_mood = str(parsed.get("mood", mood)).strip().title()
        final_mood = candidate_mood if candidate_mood in VALID_MOODS else mood
        raw_tags = parsed.get("tags", [])
        if isinstance(raw_tags, list):
            cleaned = [str(t).strip().lower() for t in raw_tags if str(t).strip()]
            merged_tags = list(dict.fromkeys([*tags, *cleaned]))[:8]
        else:
            merged_tags = tags
        return final_mood, merged_tags
    except Exception:
        return mood, tags


async def analyze_audio(
    path: Path,
    *,
    settings: Settings | None = None,
    use_llm: bool = False,
) -> AnalysisResult:
    """Analyze an audio file using DSP (for WAV) and filename heuristics (all formats)."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Audio file not found: {resolved}")

    sha256 = compute_sha256(resolved)
    hints = parse_filename_hints(resolved)
    title = resolved.stem

    bpm: float | None = hints.bpm
    bpm_confidence = 0.4 if hints.bpm is not None else 0.0
    musical_key: str | None = hints.musical_key
    key_confidence = 0.4 if hints.musical_key is not None else 0.0
    energy = 0.45
    centroid_hz = 1200.0
    duration_seconds: float | None = None
    analysis_source = "filename_hints"

    if resolved.suffix.lower() == ".wav":
        samples, sample_rate = read_wav_mono(resolved)
        duration_seconds = round(len(samples) / float(sample_rate), 3) if sample_rate > 0 else 0.0

        dsp_bpm, dsp_bpm_conf = estimate_bpm(samples, sample_rate)
        dsp_key, dsp_key_conf = detect_musical_key(samples, sample_rate)
        energy, centroid_hz = compute_energy_and_brightness(samples, sample_rate)

        if dsp_bpm is not None:
            bpm = dsp_bpm
            bpm_confidence = dsp_bpm_conf
        if dsp_key is not None and dsp_key_conf > 0.15:
            musical_key = dsp_key
            key_confidence = dsp_key_conf
        analysis_source = "dsp_wav"

    mood, auto_tags = classify_mood(energy, centroid_hz, musical_key, bpm)
    combined_tags = list(dict.fromkeys([*auto_tags, *hints.tags]))

    for hint_mood in VALID_MOODS:
        if hint_mood.lower() in hints.tags and analysis_source == "filename_hints":
            mood = hint_mood
            break

    if use_llm and settings is not None:
        mood, combined_tags = await _refine_mood_and_tags_llm(
            title=title,
            bpm=bpm,
            musical_key=musical_key,
            mood=mood,
            energy=energy,
            tags=combined_tags,
            settings=settings,
        )

    return AnalysisResult(
        file_path=str(resolved),
        title=title,
        bpm=bpm,
        bpm_confidence=bpm_confidence,
        musical_key=musical_key,
        key_confidence=key_confidence,
        mood=mood,
        energy=energy,
        spectral_centroid_hz=centroid_hz,
        duration_seconds=duration_seconds,
        tags=tuple(combined_tags),
        sha256=sha256,
        analysis_source=analysis_source,
    )
