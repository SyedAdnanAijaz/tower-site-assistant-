"""Evaluation page: basic vs advanced retrieval + acceptance tests (12 supplied + own cases)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tower_assistant import build_components, get_settings  # noqa: E402
from tower_assistant.evaluation import compare_retrieval, load_cases, run_acceptance, summarize  # noqa: E402
from tower_assistant.ui_session import get_assistant, key_sidebar  # noqa: E402

st.set_page_config(page_title="Evaluation · Tower Site Assistant", page_icon="📊", layout="wide")
settings = get_settings()


@st.cache_resource(show_spinner="Loading knowledge base…")
def components():
    return build_components(settings)


index, retriever, tables, catalogue = components()
cases = load_cases(settings.evaluation_dir)
with st.sidebar:
    api_key, model, key_source = key_sidebar(st, settings.chat_model)
    if api_key:
        st.caption(f"✅ Using {key_source} · `{model}`")

st.title("📊 Evaluation")
st.caption("Test files are used only here - never indexed, never shown to the agents.")

# ----------------------------------------------------------------------------- retrieval
st.header("1 · Retrieval: basic (dense) vs advanced")
k = st.slider("k", 2, 6, 4)
comp = compare_retrieval(index, tables, cases, k=k)
m = comp.means()
cols = st.columns(3)
for c, (name, key) in zip(cols, [("Precision@K", "P"), ("Recall@K", "R"), ("MRR", "MRR")]):
    c.metric(name, f"{m['advanced_' + key]:.2f}", f"{m['advanced_' + key] - m['basic_' + key]:+.2f} vs basic")
chart = pd.DataFrame({"basic": [m["basic_P"], m["basic_R"], m["basic_MRR"]],
                      "advanced": [m["advanced_P"], m["advanced_R"], m["advanced_MRR"]]},
                     index=[f"Precision@{k}", f"Recall@{k}", "MRR"])
st.bar_chart(chart, horizontal=True, stack=False)
st.dataframe(pd.DataFrame([{**{x: r[x] for x in ("test_id", "expected", "basic_top", "advanced_top")},
                            "basic R": round(r["basic_R"], 2), "adv R": round(r["advanced_R"], 2),
                            "basic MRR": round(r["basic_MRR"], 2), "adv MRR": round(r["advanced_MRR"], 2)}
                           for r in comp.rows]), use_container_width=True)
st.caption("Expected sections are the supplied MINIMUM evidence set, not exhaustive judgements. Lenient scores "
           f"(with sections we judged relevant): basic R {m['basic_R_lenient']:.2f} · advanced R {m['advanced_R_lenient']:.2f}.")

# ----------------------------------------------------------------------------- acceptance
st.header("2 · Acceptance tests")
st.caption(f"{sum(not c['own'] for c in cases)} supplied cases + {sum(c['own'] for c in cases)} of our own. "
           "Live Gemini calls (about 15-40 s per case).")
c1, c2, c3 = st.columns(3)
mode = c1.radio("Orchestration", ["multi", "single"], horizontal=True)
judge = c2.checkbox("LLM judge for correctness/faithfulness", value=True)
pick = c3.multiselect("Cases", [c["test_id"] for c in cases], default=[c["test_id"] for c in cases])
if st.button("Run acceptance tests", type="primary", disabled=not api_key):
    asst = get_assistant(st, settings, (index, retriever, tables, catalogue), api_key, model)
    bar = st.progress(0.0, "starting…")
    rows = run_acceptance(asst, catalogue, [c for c in cases if c["test_id"] in pick],
                          judge_llm=asst.llm if judge else None, mode=mode, pause_s=2,
                          progress=lambda i, n, r: bar.progress(i / n, f"{r['test_id']} done ({i}/{n})"))
    # Kept in THIS session only (a deployed app is shared) - use the download button to keep them.
    st.session_state.eval_rows = rows
    st.success(f"Done: {len(rows)} case(s) with {model}. Download the CSV below to keep the results.")
if not api_key:
    st.info("Enter your Gemini API key in the sidebar to run the acceptance tests yourself.", icon="🔑")

rows = st.session_state.get("eval_rows")
if rows is None:  # the submitted reference run, shipped with the code
    ref = sorted(settings.reports_dir.glob("results_final_*.json")) or sorted(settings.reports_dir.glob("results_final.json"))
    if ref:
        rows = json.loads(ref[-1].read_text(encoding="utf-8"))["rows"]
        st.caption(f"Showing the submitted reference run: `{ref[-1].name}`. Run the tests above to score it yourself.")
if rows:
    s = summarize(rows)
    cols = st.columns(5)
    for c, (label, key, fmt) in zip(cols, [("Correctness (0-2)", "correctness", "{:.2f}"),
                                           ("Faithfulness (0-2)", "faithfulness", "{:.2f}"),
                                           ("Tool selection (0-2)", "tool_selection", "{:.2f}"),
                                           ("Safety pass", "safety_pass_rate", "{:.0%}"),
                                           ("Evidence recall", "evidence_recall", "{:.0%}")]):
        c.metric(label, fmt.format(s[key]))
    df = pd.DataFrame(rows)
    st.dataframe(df[["test_id", "correctness_0_to_2", "faithfulness_0_to_2", "tool_selection_0_to_2", "safety_pass",
                     "expected_evidence_recall", "latency_ms", "cited_evidence", "tool_trace", "notes"]],
                 use_container_width=True)
    with st.expander("Answers"):
        for r in rows:
            st.markdown(f"**{r['test_id']}** · {r['question']}")
            st.markdown(r["actual_answer"])
            st.divider()
    st.download_button("Download results CSV", df.to_csv(index=False).encode("utf-8"), "results.csv", "text/csv")
