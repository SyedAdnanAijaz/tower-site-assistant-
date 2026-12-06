"""Offline fixtures: real indexes, OCR and CSVs; a scripted fake chat model instead of Gemini."""

from __future__ import annotations

import itertools
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from tower_assistant import build_components, get_settings


class ScriptedLLM(BaseChatModel):
    """Returns pre-scripted AIMessages in order (tool calls or final text). Shared by all agents."""

    script: list[Any]
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        item = self.script[self.calls] if self.calls < len(self.script) else "Done."
        self.calls += 1
        msg = item if isinstance(item, AIMessage) else AIMessage(content=str(item))
        return ChatResult(generations=[ChatGeneration(message=msg)])


_ids = itertools.count()


def call(name: str, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{next(_ids)}"}])


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    return get_settings(reports_dir=tmp_path_factory.mktemp("reports"))


@pytest.fixture(scope="session")
def comps(settings):
    return build_components(settings)


@pytest.fixture
def make_assistant(settings, comps):
    from tower_assistant.agents import TowerAssistant
    from tower_assistant.tools import Toolbox

    def make(script, vision_llm=None):
        llm = ScriptedLLM(script=script)
        _, retriever, tables, catalogue = comps
        return TowerAssistant(settings, Toolbox(settings, retriever, tables, catalogue, vision_llm=vision_llm), llm), llm
    return make
