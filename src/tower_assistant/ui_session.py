"""Per-user Gemini key + model for the Streamlit app (shared by every page).

On a deployed app many people share ONE server process, so a user's key must never go into
``os.environ`` (global) or any cache shared between sessions. Here it lives only in that browser
session's ``st.session_state`` and is handed straight to the Gemini client. It is never logged,
written to disk, traced or shown again after entry.

Priority: the key typed in the sidebar -> an operator key from Streamlit secrets -> GOOGLE_API_KEY in
the environment (local development). If none exists, the app asks for a key.
"""

from __future__ import annotations

import hashlib
import os

MODELS = ["gemini-2.5-flash", "gemini-3.1-flash-lite", "gemini-2.5-pro", "gemini-3.5-flash"]
CUSTOM = "Other (type a model id)…"


def _server_key(st) -> str | None:
    try:
        if "GOOGLE_API_KEY" in st.secrets:
            return str(st.secrets["GOOGLE_API_KEY"])
    except Exception:  # noqa: BLE001 - no secrets file
        pass
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")


def key_sidebar(st, default_model: str) -> tuple[str | None, str, str]:
    """Render the key/model controls. Returns (api_key or None, model, source label)."""
    st.markdown("**Gemini access**")
    st.text_input("Your Gemini API key", type="password", key="tsa_user_key",
                  placeholder="AIza… (from aistudio.google.com)",
                  help="Used only for your browser session, sent only to Google's Gemini API. Never stored, logged or "
                       "shared with other users. Closing the tab forgets it.")
    options = MODELS if default_model in MODELS else [default_model] + MODELS
    choice = st.selectbox("Model", options + [CUSTOM], index=options.index(default_model), key="tsa_model_choice",
                          help="Each model has its own free-tier quota. If one is rate-limited, try another.")
    model = st.text_input("Model id", key="tsa_model_custom").strip() if choice == CUSTOM else choice
    user_key = (st.session_state.get("tsa_user_key") or "").strip()
    if user_key:
        return user_key, model or default_model, "your key"
    server = _server_key(st)
    if server:
        return server, model or default_model, "server key"
    return None, model or default_model, "none"


def get_assistant(st, settings, components, api_key: str, model: str):
    """One assistant per (key, model) per browser session - never shared across users."""
    from .agents import TowerAssistant, build_llm
    from .tools import Toolbox

    fingerprint = hashlib.sha256(f"{api_key}|{model}".encode()).hexdigest()[:16]  # the key itself is not kept twice
    cached = st.session_state.get("tsa_assistant")
    if cached and cached[0] == fingerprint:
        return cached[1]
    index, retriever, tables, catalogue = components
    llm = build_llm(settings, api_key=api_key, model=model)
    asst = TowerAssistant(settings, Toolbox(settings, retriever, tables, catalogue, vision_llm=llm), llm)
    st.session_state["tsa_assistant"] = (fingerprint, asst)
    return asst
