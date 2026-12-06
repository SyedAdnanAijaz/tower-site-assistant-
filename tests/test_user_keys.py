"""Per-user Gemini keys for the deployed app: session-only, never global, friendly errors."""

import os

from tower_assistant.agents import build_llm, explain_provider_error
from tower_assistant.ui_session import get_assistant, key_sidebar


class FakeSt:
    """Just enough of Streamlit's API for the key helpers."""

    def __init__(self, typed_key="", model="gemini-3.1-flash-lite", secrets=None):
        self.session_state = {"tsa_user_key": typed_key}
        self.secrets = secrets or {}
        self._model = model

    def markdown(self, *a, **k):
        pass

    def text_input(self, *a, key=None, **k):
        return self.session_state.get(key, "")

    def selectbox(self, label, options, index=0, key=None, **k):
        return self._model if self._model in options else options[index]


def test_typed_key_is_session_only(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    st = FakeSt(typed_key="  AIza-user-key  ")
    key, model, source = key_sidebar(st, "gemini-2.5-flash")
    assert key == "AIza-user-key" and model == "gemini-3.1-flash-lite" and source == "your key"
    assert "AIza-user-key" not in os.environ.values()  # never written to the shared process environment


def test_no_key_anywhere(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert key_sidebar(FakeSt(), "gemini-2.5-flash")[0] is None


def test_operator_secret_is_a_fallback_only(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    st = FakeSt(secrets={"GOOGLE_API_KEY": "server-key"})
    assert key_sidebar(st, "gemini-2.5-flash")[:3:2] == ("server-key", "server key")
    st2 = FakeSt(typed_key="mine", secrets={"GOOGLE_API_KEY": "server-key"})
    assert key_sidebar(st2, "gemini-2.5-flash")[0] == "mine"  # the user's own key always wins


def test_client_uses_the_given_key_not_the_environment(settings, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    llm = build_llm(settings, api_key="AIza-test-key-123", model="gemini-3.1-flash-lite")
    assert llm.google_api_key.get_secret_value() == "AIza-test-key-123" and llm.model.endswith("gemini-3.1-flash-lite")
    assert "AIza-test-key-123" not in repr(llm)  # SecretStr: not exposed in reprs/logs


def test_assistant_per_session_and_key(settings, comps, monkeypatch):
    st = FakeSt()
    a1 = get_assistant(st, settings, comps, "key-one", "gemini-3.1-flash-lite")
    assert get_assistant(st, settings, comps, "key-one", "gemini-3.1-flash-lite") is a1  # reused within the session
    assert get_assistant(st, settings, comps, "key-two", "gemini-3.1-flash-lite") is not a1  # new key -> new client
    other_user = FakeSt()
    assert get_assistant(other_user, settings, comps, "key-one", "gemini-3.1-flash-lite") is not a1  # never shared
    assert "key-one" not in str(st.session_state["tsa_assistant"][0])  # only a fingerprint is kept


def test_provider_errors_are_explained():
    class GoogleRateLimitError(Exception):
        pass

    assert "quota" in explain_provider_error(GoogleRateLimitError("429 RESOURCE_EXHAUSTED"))
    assert "key was rejected" in explain_provider_error(Exception("400 API key not valid. Please pass a valid API key."))
    assert "not available" in explain_provider_error(Exception("404 model not found"))
