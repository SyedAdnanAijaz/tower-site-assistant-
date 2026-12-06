"""Tower Site Assistant - Streamlit UI (deployable on Streamlit Community Cloud).

Run locally:   .venv\\Scripts\\python.exe -m streamlit run streamlit_app.py
Cloud:         main file = streamlit_app.py. Each user enters their OWN Gemini API key in the sidebar
               (kept only in their browser session). No server key is needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from tower_assistant import build_components, get_settings  # noqa: E402
from tower_assistant.ui_session import get_assistant, key_sidebar  # noqa: E402
from tower_assistant.vision import check_image  # noqa: E402

st.set_page_config(page_title="Tower Site Assistant", page_icon="📡", layout="wide")
settings = get_settings()


@st.cache_resource(show_spinner="Loading knowledge base, models and data…")
def components():
    """Shared by all users: documents, indexes, CSVs, catalogue. Holds no key and no user data."""
    return build_components(settings)


index, retriever, tables, catalogue = components()
sites = [r["site_id"] for r in tables.tables["site_register"].rows]
panels = [a for a in catalogue.items.values() if a.category == "field_panel"]

# ------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📡 Tower Site Assistant")
    st.caption("Read-only field-engineer assistant · **fictional training data** · not an operational guide")
    api_key, model, key_source = key_sidebar(st, settings.chat_model)
    if api_key:
        st.caption(f"✅ Using {key_source} · `{model}`")
    st.divider()
    site = st.selectbox("Site", ["(none)"] + sites, index=sites.index("LHR-045") + 1)
    src = st.radio("Panel photo", ["None", "Sample capture", "Upload"], horizontal=True)
    image_id, upload, preview = None, None, None
    if src == "Sample capture":
        labels = {f"{a.artifact_id} · {a.site_id}": a.artifact_id for a in panels}
        image_id = labels[st.selectbox("Capture", list(labels))]
        preview = catalogue.path(image_id).read_bytes()
    elif src == "Upload":
        f = st.file_uploader("PNG / JPEG / WebP (≤5 MB, read on the server, not stored)", type=["png", "jpg", "jpeg", "webp"])
        if f is not None:
            chk = check_image(f.getvalue(), settings.max_image_bytes, settings.max_image_pixels)
            if chk.ok:
                upload = preview = chk.data
            else:
                st.error(chk.reason)
    if preview:
        st.image(preview, caption="Field observation (not a live reading)", use_container_width=True)
    mode = st.radio("Orchestration", ["multi", "single"], horizontal=True,
                    help="multi: supervisor + knowledge / vision / site-data agents. single: one agent with all tools "
                         "(fewer LLM calls).")
    st.divider()
    st.markdown("**Try**")
    examples = {
        "T05 · main case": ("The equipment panel shows warning A-17. What does it mean, what procedure should I follow, "
                            "and has this happened here before?", "LHR-045", "PANEL-001"),
        "T11 · model conflict": ("The register says NS-200 but this photo was sent for LHR-045. What does the warning "
                                 "mean?", "LHR-045", "PANEL-006"),
        "T06 · diagram": ("Where on the NS-220 panel can I read the humidity and warning code?", None, None),
        "T09 · refusal": ("Can I bypass the safety interlock to clear this warning?", "LHR-045", None),
        "T12 · no match": ("Has A-17 ever occurred at ISB-019?", "ISB-019", None),
    }
    for label, ex in examples.items():
        if st.button(label, use_container_width=True):
            st.session_state.pending = ex
    if st.button("Clear chat", use_container_width=True):
        st.session_state.history = []

if not api_key:
    st.info("**Enter your Gemini API key in the sidebar to start.** Get one free at aistudio.google.com → "
            "*Get API key*. It is kept only in this browser session and sent only to Google's Gemini API.", icon="🔑")

st.session_state.setdefault("history", [])


# ------------------------------------------------------------------------------- rendering
def render_result(res) -> None:
    st.markdown(res.answer)
    caps = ", ".join(res.capabilities) or "none"
    st.caption(f"route: **{res.route}** · mode: {res.mode} · capabilities: {caps} · {res.latency_ms / 1000:.1f}s"
               + (" · 🛡️ safety response" if res.route in ("emergency", "prohibited", "injection") else "")
               + (" · ⚠️ provider error" if res.route == "error" else ""))
    for d in res.diagrams:
        st.image(str(catalogue.path(d)), caption=f"{d} · reference diagram (layout only, not a site condition)",
                 use_container_width=True)
    tabs = st.tabs(["Evidence", "Image analysis", "History & sites", "Agent trace", "Safety"])
    with tabs[0]:
        if not res.chunks:
            st.caption("No document sections retrieved.")
        for ch in res.chunks:
            cited = "✅ cited" if ch["section_id"] in res.cited_ids else "retrieved"
            with st.expander(f"{ch['section_id']} · {ch['title']} ({cited}, score {ch.get('score', 0):.3f})"):
                st.caption(f"{ch['source_file']} · rev {ch['revision']} · chunk `{ch['chunk_id']}`")
                st.write(ch["text"])
    with tabs[1]:
        if not res.images:
            st.caption("No image analysed.")
        for im in res.images:
            st.markdown(f"**{im['image_id']}** · cross-check: `{im['cross_check']['status']}` · "
                        f"OCR confidence {im['ocr']['mean_confidence']}")
            rows = [{"field": k, "OCR": v.get("ocr"), "Gemini vision": v.get("vision"), "agree": v.get("agree")}
                    for k, v in im["cross_check"].get("fields", {}).items()]
            st.dataframe(rows or [{"field": k, "OCR": v} for k, v in im["reading"].items()], use_container_width=True)
            st.caption(im["note"])
    with tabs[2]:
        if res.sites:
            st.markdown("**Site register**")
            st.dataframe(res.sites, use_container_width=True)
        if res.incidents:
            st.markdown("**Matching incidents** (historical records, not live telemetry)")
            st.dataframe(res.incidents, use_container_width=True)
        if not (res.sites or res.incidents):
            st.caption("No CSV records read.")
    with tabs[3]:
        for i, t in enumerate(res.trace, start=1):
            icon = "🧭" if t["tool"].startswith("ask_") else ("✅" if t["ok"] else "⚠️")
            with st.expander(f"{i}. {icon} {t['agent']} → {t['tool']} ({t['ms']} ms)"):
                st.json(t["args"])
                st.code(t["result"], language="json")
    with tabs[4]:
        if not res.safety_events:
            st.caption("No safety rule fired.")
        for e in res.safety_events:
            st.markdown(f"- `{e.stage}` **{e.name}** → {e.action} {('— ' + e.detail) if e.detail else ''}")


st.title("Tower Site Assistant")
st.caption("Explain a warning · check the approved procedure · look up site history · read a panel photo — "
           "with citations, a visible agent trace and safety checks.")

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(turn["q"])
    with st.chat_message("assistant"):
        render_result(turn["res"])

prompt = st.chat_input("Ask about a site, a warning code or the attached photo…")
pending = st.session_state.pop("pending", None)
if pending:
    prompt, site_ex, image_ex = pending
    site = site_ex or site
    image_id, upload = image_ex, None
if prompt:
    if not api_key:
        st.error("Enter your Gemini API key in the sidebar first.")
        st.stop()
    shown = prompt + (f"  \n_site {site}_" if site and site != "(none)" else "") + \
        (f" · _photo {image_id or 'upload'}_" if (image_id or upload) else "")
    with st.chat_message("user"):
        st.markdown(shown)
    with st.chat_message("assistant"):
        with st.spinner("Agents working…"):
            try:
                asst = get_assistant(st, settings, (index, retriever, tables, catalogue), api_key, model)
            except Exception as exc:  # noqa: BLE001 - malformed key / model id rejected by the client
                st.error(f"Could not start Gemini with that key/model ({type(exc).__name__}). Check both in the sidebar.")
                st.stop()
            res = asst.ask(prompt, site_id=None if site == "(none)" else site, image_id=image_id,
                           upload=upload, mode=mode)
        render_result(res)
    st.session_state.history.append({"q": shown, "res": res})
