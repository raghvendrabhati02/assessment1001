"""Configuration management for TripMate loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "destinations"


class Settings(BaseModel):
    """Runtime settings for TripMate."""

    gemini_api_key: str | None = Field(default=None)
    model_name: str = Field(default="gemini-3.5-flash-lite")
    embedding_backend: Literal["local_tfidf", "gemini", "sentence_transformer"] = Field(
        default="local_tfidf"
    )
    embedding_model: str = Field(default="gemini-embedding-001")
    data_path: Path = Field(default=DEFAULT_DATA_PATH)
    max_agent_steps: int = Field(default=6, ge=1, le=20)
    weather_timeout_sec: float = Field(default=8.0, gt=0.5, le=60.0)
    rag_top_k: int = Field(default=3, ge=1, le=10)
    rag_min_score: float = Field(default=0.08, ge=0.0, le=1.0)
    log_level: str = Field(default="INFO")
    trace_log_file: Path | None = Field(default=PROJECT_ROOT / "logs" / "tripmate_traces.jsonl")

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> Settings:
        """Load settings from environment variables and optional .env file."""
        load_dotenv(dotenv_path=env_file or (PROJECT_ROOT / ".env"), override=False)

        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if api_key == "your_gemini_api_key_here":
            api_key = None

        trace_file_env = os.getenv("TRIPMATE_TRACE_LOG_FILE")
        trace_log_file: Path | None
        if trace_file_env == "":
            trace_log_file = None
        elif trace_file_env:
            trace_log_file = Path(trace_file_env)
            if not trace_log_file.is_absolute():
                trace_log_file = PROJECT_ROOT / trace_log_file
        else:
            trace_log_file = PROJECT_ROOT / "logs" / "tripmate_traces.jsonl"

        data_path_env = os.getenv("TRIPMATE_DATA_PATH")
        if data_path_env:
            data_path = Path(data_path_env)
            if not data_path.is_absolute():
                data_path = PROJECT_ROOT / data_path
        else:
            data_path = DEFAULT_DATA_PATH

        backend = os.getenv("TRIPMATE_EMBEDDING_BACKEND", "local_tfidf")

        return cls(
            gemini_api_key=api_key,
            model_name=os.getenv("TRIPMATE_MODEL", "gemini-3.5-flash-lite"),
            embedding_backend=backend,  # type: ignore[arg-type]
            embedding_model=os.getenv("TRIPMATE_EMBEDDING_MODEL", "gemini-embedding-001"),
            data_path=data_path,
            max_agent_steps=int(os.getenv("TRIPMATE_MAX_AGENT_STEPS", "6")),
            weather_timeout_sec=float(os.getenv("TRIPMATE_WEATHER_TIMEOUT_SEC", "8.0")),
            rag_top_k=int(os.getenv("TRIPMATE_RAG_TOP_K", "3")),
            rag_min_score=float(os.getenv("TRIPMATE_RAG_MIN_SCORE", "0.08")),
            log_level=os.getenv("TRIPMATE_LOG_LEVEL", "INFO").upper(),
            trace_log_file=trace_log_file,
        )
