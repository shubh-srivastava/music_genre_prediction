"""Shared configuration for the hierarchical music genre prediction pipeline."""

from __future__ import annotations

from pathlib import Path

AUDIO_EXTENSIONS = {".au", ".flac", ".m4a", ".mp3", ".ogg", ".wav"}

DEFAULT_DATA_RAW_DIR = Path("data_raw")
DEFAULT_FEATURES_DIR = Path("features")
DEFAULT_CHECKPOINT_DIR = Path("checkpoints")
DEFAULT_REPORT_DIR = Path("reports")
DEFAULT_PLAN_CSV = Path("data_plan.csv")
DEFAULT_MANIFEST_CSV = Path("data_manifest.csv")

# 2-Level Strict Macro-Genres (6) -> Nested Leaf Sub-Genres (10)
GENRE_HIERARCHY: dict[str, list[str]] = {
    "indian_traditional": ["indian_classical", "ghazal"],
    "retro_bollywood": ["retro_bollywood"],
    "edm": ["edm"],
    "hiphop": ["desi_hiphop", "punjabi_hiphop_trap"],
    "modern_melodic": ["acoustic_indie", "bollywood_romantic"],
    "desi_dance": ["punjabi", "bollywood_dance"],
}

MAX_DISK_GB = 50.0
MERT_MODEL_NAME = "m-a-p/MERT-v1-95M"
WHISPER_MODEL_NAME = "openai/whisper-base"
