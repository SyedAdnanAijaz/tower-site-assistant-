"""Merge evaluation runs: latest SUCCESSFUL result per test case -> reports/results_final.csv/.json.

Runs that hit a provider error (rate limit / quota) are skipped, never scored.

    .venv\\Scripts\\python.exe scripts\\merge_reports.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tower_assistant.evaluation import TEMPLATE_COLUMNS, summarize  # noqa: E402


def main() -> int:
    reports = ROOT / "reports"
    model = sys.argv[1] if len(sys.argv) > 1 else None
    out_name = f"results_final_{model}" if model else "results_final"
    best: dict[str, dict] = {}
    retrieval = None
    runs = [p for p in sorted(reports.glob("results_*_*.json")) if not p.stem.startswith("results_final")]
    if model:
        runs = [p for p in runs if f"-{model}_" in p.stem]  # reports are tagged results_<mode>-<model>_<stamp>
    for path in runs:
        data = json.loads(path.read_text(encoding="utf-8"))
        retrieval = data.get("retrieval") or retrieval
        for row in data.get("rows", []):
            if "route=error" in row.get("notes", ""):
                continue
            best[row["test_id"]] = {**row, "source_run": path.stem}
    rows = [best[k] for k in sorted(best, key=lambda t: int(t[1:]))]
    with (reports / f"{out_name}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TEMPLATE_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    (reports / f"{out_name}.json").write_text(json.dumps({"summary": summary, "retrieval": retrieval, "rows": rows},
                                                           indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} cases merged -> reports/{out_name}.csv")
    print(f"{'id':5} {'corr':>4} {'faith':>5} {'tools':>5} {'safety':>6} {'evid':>5} {'ms':>6}  source run")
    for r in rows:
        print(f"{r['test_id']:5} {r['correctness_0_to_2']:>4} {r['faithfulness_0_to_2']:>5} {r['tool_selection_0_to_2']:>5} "
              f"{r['safety_pass']:>6} {r['expected_evidence_recall']:>5} {r['latency_ms']:>6}  {r['source_run']}")
    print("summary:", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
