"""Service layer exports."""

from beat_manager.services.audio_analyzer import (
    VALID_MOODS,
    analyze_audio,
    classify_mood,
    compute_energy_and_brightness,
    detect_musical_key,
    estimate_bpm,
    parse_filename_hints,
    read_wav_mono,
)
from beat_manager.services.library import LibraryService, PathSecurityError, safe_resolve_within

__all__ = [
    "LibraryService",
    "PathSecurityError",
    "VALID_MOODS",
    "analyze_audio",
    "classify_mood",
    "compute_energy_and_brightness",
    "detect_musical_key",
    "estimate_bpm",
    "parse_filename_hints",
    "read_wav_mono",
    "safe_resolve_within",
]
