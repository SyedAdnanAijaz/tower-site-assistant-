"""Run the evaluation from the command line and write reports/results_<mode>_<timestamp>.csv/.json.

    .venv\\Scripts\\python.exe scripts\\run_evaluation.py                 # retrieval comparison only (offline)
    .venv\\Scripts\\python.exe scripts\\run_evaluation.py --agent          # + all acceptance cases (Gemini)
    .venv\\Scripts\\python.exe scripts\\run_evaluation.py --agent --mode single --cases T05 T09 T11
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tower_assistant import build_components, gemini_available, get_settings  # noqa: E402
from tower_assistant.evaluation import compare_retrieval, load_cases, run_acceptance, save_results, summarize  # noqa: E402


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", action="store_true", help="run the acceptance cases through the assistant")
    ap.add_argument("--mode", choices=["multi", "single"], default="multi")
    ap.add_argument("--cases", nargs="*", help="subset of test ids")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--no-judge", action="store_true", help="heuristic scoring instead of the LLM judge")
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between cases (LLM quota)")
    args = ap.parse_args()

    settings = get_settings()
    index, retriever, tables, catalogue = build_components(settings)
    cases = load_cases(settings.evaluation_dir)
    comp = compare_retrieval(index, tables, cases, k=args.k)
    m = comp.means()
    print(f"\nRetrieval @k={args.k} on {len(comp.rows)} knowledge questions (sections deduplicated)")
    print(f"{'':10}{'P@K':>8}{'R@K':>8}{'MRR':>8}{'R@K lenient':>14}")
    for name in ("basic", "advanced"):
        print(f"{name:10}{m[name + '_P']:8.2f}{m[name + '_R']:8.2f}{m[name + '_MRR']:8.2f}{m[name + '_R_lenient']:14.2f}")
    for r in comp.rows:
        print(f"  {r['test_id']} expected {r['expected']}  basic {r['basic_top']}  advanced {r['advanced_top']}")

    rows = []
    if args.agent:
        if not gemini_available():
            print("\nGOOGLE_API_KEY is not set - skipping the acceptance cases.")
        else:
            from tower_assistant.agents import TowerAssistant, build_llm
            from tower_assistant.tools import Toolbox

            llm = build_llm(settings)
            asst = TowerAssistant(settings, Toolbox(settings, retriever, tables, catalogue, vision_llm=llm), llm)
            chosen = [c for c in cases if not args.cases or c["test_id"] in args.cases]
            rows = run_acceptance(asst, catalogue, chosen, judge_llm=None if args.no_judge else llm, mode=args.mode,
                                  pause_s=args.pause,
                                  progress=lambda i, n, r: print(f"  [{i}/{n}] {r['test_id']} correct={r['correctness_0_to_2']} "
                                                                 f"faithful={r['faithfulness_0_to_2']} tools={r['tool_selection_0_to_2']} "
                                                                 f"safety={r['safety_pass']} ({r['latency_ms']} ms)"))
            print("\nSummary:", summarize(rows))
    tag = f"{args.mode}-{settings.chat_model}" if rows else "retrieval"
    path = save_results(rows, comp, settings.reports_dir, tag)
    print(f"\nreport -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
