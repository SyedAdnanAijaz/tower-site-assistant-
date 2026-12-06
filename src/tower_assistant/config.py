"""Settings and paths. Everything (data, model caches, logs, temp) stays inside the project folder."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Model caches and temp files live in the project, never in the user profile.
_ARTIFACTS = PROJECT_ROOT / "artifacts"
os.environ.setdefault("HF_HOME", str(_ARTIFACTS / "hf_home"))
os.environ.setdefault("FASTEMBED_CACHE_PATH", str(_ARTIFACTS / "models"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def _load_env() -> None:
    """GOOGLE_API_KEY from the environment, a local .env (never committed) or Streamlit secrets."""
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env", override=False)
    except ImportError:
        pass


_load_env()


@dataclass(frozen=True)
class Settings:
    # --- data -----------------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"
    kb_dir: Path = PROJECT_ROOT / "data" / "knowledge_base"
    site_register: Path = PROJECT_ROOT / "data" / "structured" / "site_register.csv"
    incident_history: Path = PROJECT_ROOT / "data" / "structured" / "incident_history.csv"
    artifact_catalogue: Path = PROJECT_ROOT / "data" / "structured" / "artifact_catalogue.json"
    evaluation_dir: Path = PROJECT_ROOT / "data" / "evaluation"  # never indexed, never used at runtime
    reports_dir: Path = PROJECT_ROOT / "reports"
    models_dir: Path = _ARTIFACTS / "models"
    ocr_cache_dir: Path = _ARTIFACTS / "ocr_cache"

    # --- models -----------------------------------------------------------------
    chat_model: str = field(default_factory=lambda: os.getenv("TSA_CHAT_MODEL", "gemini-2.5-flash"))
    embedding_model: str = "BAAI/bge-small-en-v1.5"  # fastembed (ONNX)
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"  # fastembed cross-encoder (ONNX)
    temperature: float = 0.0

    # --- retrieval (advanced RAG) ---------------------------------------------------
    top_k: int = 4
    fetch_k: int = 12
    rrf_k: int = 60
    exact_weight: float = 2.0  # chunk whose title names the exact model/code asked about
    min_rerank_prob: float = 0.02  # below this a chunk is reported as low relevance

    # --- agents -------------------------------------------------------------------
    orchestration: str = field(default_factory=lambda: os.getenv("TSA_ORCHESTRATION", "multi"))  # multi | single
    supervisor_max_calls: int = 8  # model calls per request (supervisor)
    specialist_max_calls: int = 5  # model calls per specialist delegation
    max_tool_calls: int = 12  # tool calls per request, across all agents

    # --- uploads ------------------------------------------------------------------
    max_image_bytes: int = 5_000_000
    max_image_pixels: int = 25_000_000

    def with_overrides(self, **kw) -> "Settings":
        return replace(self, **kw)


def get_settings(**overrides) -> Settings:
    return Settings(**overrides)


def gemini_available() -> bool:
    return bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
