"""Centralized configuration for Campus Policy Helpdesk.

Loads environment variables from `.env` if present and exposes typed
configuration helpers without ever hardcoding or leaking API credentials.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class AppConfig:
    """Application settings resolved from environment variables."""

    project_root: Path = PROJECT_ROOT
    chroma_persist_dir: Path = Path(
        os.getenv("CHROMA_PERSIST_DIR", str(PROJECT_ROOT / "data" / "chroma_db"))
    )
    sqlite_db_path: Path = Path(
        os.getenv("SQLITE_DB_PATH", str(PROJECT_ROOT / "data" / "helpdesk.db"))
    )
    upload_dir: Path = Path(
        os.getenv("UPLOAD_DIR", str(PROJECT_ROOT / "data" / "uploads"))
    )
    sample_docs_dir: Path = PROJECT_ROOT / "sample_documents"

    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini/gemini-3.5-flash-lite")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "8"))
    min_similarity_threshold: float = float(
        os.getenv("MIN_SIMILARITY_THRESHOLD", "0.25")
    )

    @staticmethod
    def get_gemini_api_key() -> str | None:
        """Return the configured Gemini API key from environment variables, if set."""
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if key and key.strip() and key.strip() != "your_gemini_api_key_here":
            return key.strip()
        return None

    @staticmethod
    def has_gemini_api_key() -> bool:
        """Return True if a usable Gemini API key is configured."""
        return AppConfig.get_gemini_api_key() is not None

    def ensure_directories(self) -> None:
        """Create required local storage directories if they do not exist."""
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)


def configure_runtime_env() -> None:
    """Configure writable runtime directories for CrewAI and HuggingFace caches."""
    os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    crewai_local = (PROJECT_ROOT / "data" / ".crewai_appdata").resolve()
    crewai_local.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CREWAI_STORAGE_DIR", str(crewai_local))

    hf_cache = (PROJECT_ROOT / "data" / ".hf_cache").resolve()
    hf_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hf_cache))

    # Ensure LOCALAPPDATA (Windows) is writable for CrewAI token storage
    if os.name == "nt":
        current_local = os.environ.get("LOCALAPPDATA", "")
        test_dir = Path(current_local) / "crewai" / "credentials" if current_local else None
        probe_file = test_dir / ".write_probe" if test_dir else None
        try:
            if test_dir is None or probe_file is None:
                raise PermissionError("LOCALAPPDATA unset")
            test_dir.mkdir(parents=True, exist_ok=True)
            probe_file.write_text("ok", encoding="utf-8")
            probe_file.unlink(missing_ok=True)
        except OSError:
            os.environ["LOCALAPPDATA"] = str(crewai_local)


configure_runtime_env()


def get_config() -> AppConfig:
    """Build and initialize the application configuration."""
    cfg = AppConfig()
    cfg.ensure_directories()
    return cfg
