"""Tower Site Assistant: multi-agent, multimodal, advanced-RAG field-engineer assistant (fictional training data)."""

from __future__ import annotations

from .config import Settings, gemini_available, get_settings

__all__ = ["Settings", "build_assistant", "build_components", "gemini_available", "get_settings"]


def build_components(settings: Settings):
    """Index + tables + catalogue (no LLM needed)."""
    from .artifacts import ArtifactCatalogue
    from .knowledge import AdvancedRetriever, KnowledgeIndex
    from .tables import Tables

    index = KnowledgeIndex(settings)
    return (index, AdvancedRetriever(index), Tables(settings.site_register, settings.incident_history),
            ArtifactCatalogue(settings.artifact_catalogue, settings.data_dir))


def build_assistant(settings: Settings | None = None, llm=None):
    """The full assistant. ``llm`` defaults to Gemini (needs GOOGLE_API_KEY)."""
    from .agents import TowerAssistant, build_llm
    from .tools import Toolbox

    settings = settings or get_settings()
    index, retriever, tables, catalogue = build_components(settings)
    llm = llm if llm is not None else build_llm(settings)
    return TowerAssistant(settings, Toolbox(settings, retriever, tables, catalogue, vision_llm=llm), llm)
