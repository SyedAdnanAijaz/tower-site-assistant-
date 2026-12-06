"""CSV tables (site register, incident history): read-only, validated querying.

These are structured records, so they are QUERIED with exact filters - never embedded.

``query_table`` supports
    filters      {column: value}  - identifier columns match exactly (site_id, warning_code,
                 equipment_model, incident_id, status, ...), text columns by substring
    search       free text found in any column (case-insensitive)
    date_from / date_to   on date columns (ISO yyyy-mm-dd)
    columns, sort_by, descending, limit (<= 50)
    group_by     -> counts per value instead of rows
Validation: allow-listed table names, known columns, identifier formats (site IDs like LHR-045,
warning codes like A-17, models like NS-200, incident IDs like INC-0001).
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from .knowledge import normalize

MAX_ROWS = 50
ID_FORMATS = {
    "site_id": re.compile(r"^[A-Z]{3}-\d{3}$"),
    "warning_code": re.compile(r"^[APH]-\d{2}$"),
    "equipment_model": re.compile(r"^(NS|GL)-\d{3}$"),
    "incident_id": re.compile(r"^INC-\d{4}$"),
    "asset_id": re.compile(r"^[A-Z]{2}\d{3}-\d{3}$"),
}
EXACT_COLUMNS = set(ID_FORMATS) | {"status", "region", "site_type"}
DATE_COLUMNS = {"observed_date"}


class QueryError(ValueError):
    pass


@dataclass
class Table:
    name: str
    file: str
    description: str
    header: list[str]
    rows: list[dict]

    def describe(self) -> dict:
        sample = {}
        for col in self.header:
            vals = sorted({r[col] for r in self.rows if r[col]})
            sample[col] = vals[:8] if len(vals) <= 30 else vals[:4] + ["..."]
        return {"table": self.name, "file": self.file, "description": self.description, "rows": len(self.rows),
                "columns": self.header, "example_values": sample}


def _read(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), [dict(r) for r in reader]


class Tables:
    def __init__(self, site_register: Path, incident_history: Path):
        h1, r1 = _read(site_register)
        h2, r2 = _read(incident_history)
        self.tables = {
            "site_register": Table("site_register", site_register.name,
                                   "One row per fictional site: region, recorded equipment model, asset id, site type.",
                                   h1, r1),
            "incident_history": Table("incident_history", incident_history.name,
                                      "Historical (closed) incident records: site, model, warning code, date, recorded "
                                      "reading, finding, resolution, status. NOT live telemetry.", h2, r2),
        }

    def describe(self) -> list[dict]:
        return [t.describe() for t in self.tables.values()]

    def site(self, site_id: str) -> dict | None:
        rows = self.query("site_register", {"site_id": site_id})["rows"]
        return rows[0] if rows else None

    def query(self, table: str, filters: dict[str, str] | None = None, search: str | None = None,
              date_from: str | None = None, date_to: str | None = None, columns: list[str] | None = None,
              sort_by: str | None = None, descending: bool = False, limit: int = 20,
              group_by: str | None = None) -> dict:
        t = self.tables.get(table)
        if t is None:
            raise QueryError(f"Unknown table {table!r}; available: {sorted(self.tables)}")
        filters = {k.strip(): str(v).strip() for k, v in (filters or {}).items()}
        for col in [*filters, *(columns or []), *([sort_by] if sort_by else []), *([group_by] if group_by else [])]:
            if col not in t.header:
                raise QueryError(f"Unknown column {col!r} in {table}; columns: {t.header}")
        conds = []
        for col, val in filters.items():
            if col in ("site_id", "warning_code", "equipment_model", "incident_id", "asset_id"):
                val = normalize(val).upper()
                if not ID_FORMATS[col].match(val):
                    raise QueryError(f"Invalid {col} {val!r}")
            conds.append((col, val))
        for d in (date_from, date_to):
            if d and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
                raise QueryError("Dates must be yyyy-mm-dd")
        needle = (search or "").strip().lower()

        def keep(r: dict) -> bool:
            for col, val in conds:
                if col in EXACT_COLUMNS:
                    if r[col].strip().lower() != val.lower():
                        return False
                elif val.lower() not in r[col].lower():
                    return False
            if needle and not any(needle in str(v).lower() for v in r.values()):
                return False
            date_col = next((c for c in DATE_COLUMNS if c in r), None)
            if date_col and date_from and r[date_col] < date_from:
                return False
            if date_col and date_to and r[date_col] > date_to:
                return False
            return True

        matched = [r for r in t.rows if keep(r)]
        base = {"table": table, "file": t.file, "filters": dict(conds), "search": search or None,
                "total_matches": len(matched)}
        if group_by:
            counts: dict[str, int] = {}
            for r in matched:
                counts[r[group_by] or "(blank)"] = counts.get(r[group_by] or "(blank)", 0) + 1
            return {**base, "group_by": group_by, "counts": dict(sorted(counts.items(), key=lambda x: -x[1]))}
        if sort_by:
            matched = sorted(matched, key=lambda r: r[sort_by], reverse=descending)
        limit = max(1, min(int(limit), MAX_ROWS))
        cols = columns or t.header
        return {**base, "columns": cols, "rows": [{c: r[c] for c in cols} for r in matched[:limit]],
                "truncated": len(matched) > limit,
                "note": "No matching record exists in the supplied dataset." if not matched else ""}
