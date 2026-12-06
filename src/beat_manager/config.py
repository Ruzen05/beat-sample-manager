"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings for Beat & Sample Manager."""

    db_path: Path
    library_root: Path | None = None
    host: str = "127.0.0.1"
    port: int = 8000
    llm_provider: str = "none"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 10.0

    @classmethod
    def from_env(
        cls,
        *,
        db_path: Path | None = None,
        library_root: Path | None = None,
        load_env_file: bool = True,
    ) -> Settings:
        """Build settings from environment variables with optional overrides."""
        if load_env_file:
            load_dotenv(override=False)

        resolved_db = db_path or Path(os.getenv("BEAT_MANAGER_DB_PATH", "beat_library.db"))
        env_root = os.getenv("BEAT_MANAGER_LIBRARY_ROOT", "").strip()
        resolved_root = library_root or (Path(env_root) if env_root else None)

        port_raw = os.getenv("BEAT_MANAGER_PORT", "8000").strip()
        timeout_raw = os.getenv("BEAT_MANAGER_LLM_TIMEOUT", "10.0").strip()

        return cls(
            db_path=resolved_db.expanduser(),
            library_root=resolved_root.expanduser().resolve() if resolved_root else None,
            host=os.getenv("BEAT_MANAGER_HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=int(port_raw),
            llm_provider=os.getenv("BEAT_MANAGER_LLM_PROVIDER", "none").strip().lower() or "none",
            ollama_url=os.getenv("BEAT_MANAGER_OLLAMA_URL", "http://localhost:11434").strip(),
            ollama_model=os.getenv("BEAT_MANAGER_OLLAMA_MODEL", "llama3.2").strip(),
            openai_api_key=os.getenv("BEAT_MANAGER_OPENAI_API_KEY", "").strip() or None,
            openai_base_url=os.getenv(
                "BEAT_MANAGER_OPENAI_BASE_URL", "https://api.openai.com/v1"
            ).strip(),
            openai_model=os.getenv("BEAT_MANAGER_OPENAI_MODEL", "gpt-4o-mini").strip(),
            llm_timeout_seconds=float(timeout_raw),
        )
