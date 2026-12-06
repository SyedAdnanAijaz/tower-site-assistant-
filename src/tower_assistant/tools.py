"""Read-only tools shared by all agents + the per-request evidence ledger.

Every tool call is recorded in the request's ``RunContext`` (which agent, which tool, arguments,
result summary, timing) and every identifier it returns (section, chunk, incident, artifact,
site IDs) becomes citable evidence. The safety post-check only accepts citations from this ledger.

| tool                    | capability            | reads                                  |
|-------------------------|-----------------------|----------------------------------------|
| search_knowledge        | knowledge_search      | manual / guide / SOP (advanced RAG)    |
| analyze_panel_image     | image_analysis        | a field panel capture or upload (OCR + Gemini cross-check) |
| search_artifacts        | artifact_retrieval    | artifact catalogue metadata            |
| get_reference_diagram   | artifact_retrieval    | an original reference diagram (DIAG-*) |
| describe_tables         | site_lookup           | CSV schemas                            |
| query_table             | site_lookup / site_history | site_register.csv / incident_history.csv |
"""

from __future__ import annotations

import contextvars
import json
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from .artifacts import ArtifactCatalogue
from .config import Settings
from .knowledge import AdvancedRetriever
from .tables import QueryError, Tables
from .vision import PanelAnalysis, cross_check, read_panel, vision_read

CAPABILITY = {"search_knowledge": "knowledge_search", "analyze_panel_image": "image_analysis",
              "search_artifacts": "artifact_retrieval", "get_reference_diagram": "artifact_retrieval",
              "describe_tables": "site_lookup"}


class ToolBudgetExceeded(RuntimeError):
    pass


@dataclass
class RunContext:
    max_tool_calls: int
    uploads: dict[str, bytes] = field(default_factory=dict)  # UPLOAD-1 -> sanitised PNG bytes (memory only)
    evidence_ids: set[str] = field(default_factory=set)
    evidence_text: list[str] = field(default_factory=list)
    chunks: dict[str, dict] = field(default_factory=dict)
    incidents: dict[str, dict] = field(default_factory=dict)
    sites: dict[str, dict] = field(default_factory=dict)
    images: dict[str, dict] = field(default_factory=dict)
    diagrams: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    agent: str = "assistant"

    def capabilities(self) -> set[str]:
        caps = set()
        for t in self.trace:
            if t["tool"] == "query_table":
                table = t["args"].get("table")
                caps.add("site_history" if table == "incident_history" else "site_lookup")
            elif t["tool"] == "get_reference_diagram":
                caps |= {"artifact_retrieval", "image_analysis"}  # fetches the original AND reads its labels (OCR)
            elif t["tool"] in CAPABILITY:
                caps.add(CAPABILITY[t["tool"]])
        return caps

    @property
    def image_models(self) -> set[str]:
        return {i["reading"]["equipment_model"] for i in self.images.values() if i["reading"].get("equipment_model")}

    def register_models_for(self, site_ids: set[str]) -> set[str]:
        return {s["equipment_model"] for sid, s in self.sites.items() if sid in site_ids}


_CTX: contextvars.ContextVar[RunContext | None] = contextvars.ContextVar("tsa_run_ctx", default=None)
# Which agent is calling - a context variable, so parallel delegations (threads) never mix labels.
AGENT: contextvars.ContextVar[str] = contextvars.ContextVar("tsa_agent", default="assistant")


def current() -> RunContext:
    ctx = _CTX.get()
    if ctx is None:
        raise RuntimeError("tools called outside a request")
    return ctx


def activate(ctx: RunContext):
    return _CTX.set(ctx)


def _summary(result: Any) -> str:
    s = json.dumps(result, ensure_ascii=False, default=str)
    return s if len(s) <= 600 else s[:600] + "…"


def _recorded(name: str, fn):
    def run(**kwargs):
        ctx = current()
        if len(ctx.trace) >= ctx.max_tool_calls:
            raise ToolBudgetExceeded(f"tool-call budget ({ctx.max_tool_calls}) reached")
        t0 = time.perf_counter()
        args = {k: v for k, v in kwargs.items() if v not in (None, "", [], {})}
        try:
            result, ok = fn(**kwargs), True
        except (QueryError, KeyError, ValueError) as exc:
            result, ok = {"error": str(exc).strip("'\"")}, False
        ctx.trace.append({"agent": AGENT.get(), "tool": name, "args": args, "ok": ok,
                          "ms": round((time.perf_counter() - t0) * 1000), "result": _summary(result)})
        return json.dumps(result, ensure_ascii=False, default=str)
    run.__name__ = name
    return run


# ------------------------------------------------------------------------------------ arg schemas
class _SearchArgs(BaseModel):
    query: str = Field(description="What to look up, e.g. 'meaning of warning A-17' or 'approved procedure'",
                       min_length=2, max_length=300)
    equipment_model: str | None = Field(None, description="Model if known (NS-200, NS-220, GL-100) - filters out other models")
    warning_code: str | None = Field(None, description="Warning code if known, e.g. A-17")


class _ImageArgs(BaseModel):
    image_id: str = Field(description="Field panel id (PANEL-001..PANEL-006) or an uploaded image id (UPLOAD-1)",
                          pattern=r"^(PANEL-\d{3}|UPLOAD-\d{1,2})$")


class _ArtifactSearchArgs(BaseModel):
    query: str = Field("", max_length=200, description="Words to match in the catalogue (e.g. 'humidity layout')")
    equipment_model: str | None = Field(None, description="NS-200, NS-220 or GL-100")
    category: str | None = Field(None, description="reference_diagram or field_panel",
                                 pattern=r"^(reference_diagram|field_panel)$")
    site_id: str | None = Field(None, pattern=r"^[A-Z]{3}-\d{3}$")


class _DiagramArgs(BaseModel):
    artifact_id: str = Field(description="Reference diagram id, e.g. DIAG-002", pattern=r"^DIAG-\d{3}$")


class _QueryArgs(BaseModel):
    table: str = Field(description="site_register or incident_history", pattern=r"^(site_register|incident_history)$")
    filters: dict[str, str] = Field(default_factory=dict, max_length=6,
                                    description="Exact filters, e.g. {'site_id': 'LHR-045', 'warning_code': 'A-17', "
                                                "'equipment_model': 'NS-200'}")
    search: str | None = Field(None, max_length=80, description="Free text found in any column")
    date_from: str | None = Field(None, description="yyyy-mm-dd")
    date_to: str | None = Field(None, description="yyyy-mm-dd")
    columns: list[str] | None = Field(None, max_length=12)
    sort_by: str | None = None
    descending: bool = False
    limit: int = Field(20, ge=1, le=50)
    group_by: str | None = Field(None, description="Return counts per value of this column instead of rows")


# ------------------------------------------------------------------------------------ tools
class Toolbox:
    def __init__(self, settings: Settings, retriever: AdvancedRetriever, tables: Tables,
                 catalogue: ArtifactCatalogue, vision_llm=None):
        self.s, self.retriever, self.tables, self.catalogue, self.vision_llm = settings, retriever, tables, catalogue, vision_llm

    # --- rule companions -----------------------------------------------------------------
    def _attach_rules(self, *section_ids: str) -> list[dict]:
        """Attach the document sections a tool is APPLYING, so the rule can be cited (e.g. TG-06)."""
        ctx, out = current(), []
        for sid in section_ids:
            ev = self.retriever.section(sid)
            if ev:
                ctx.chunks.setdefault(ev["chunk_id"], ev)
                ctx.evidence_ids |= {ev["section_id"], ev["chunk_id"]}
                ctx.evidence_text.append(ev["text"])
                out.append({"section_id": ev["section_id"], "chunk_id": ev["chunk_id"], "title": ev["title"],
                            "text": ev["text"]})
        return out

    # --- knowledge ------------------------------------------------------------------------
    def search_knowledge(self, query: str, equipment_model: str | None = None, warning_code: str | None = None) -> dict:
        ctx = current()
        r = self.retriever.search(query, equipment_model, warning_code)
        for h in r.hits:
            ctx.chunks[h["chunk_id"]] = h
            ctx.evidence_ids |= {h["section_id"], h["chunk_id"]}
            ctx.evidence_text.append(h["text"])
        return {"query_used": r.query, "model_filter": r.trace["model_filter"], "sub_questions": r.trace["aspects"],
                "results": [{k: h[k] for k in ("section_id", "chunk_id", "title", "source_file", "score",
                                                "low_relevance", "found_by", "text")} for h in r.hits]}

    # --- images -------------------------------------------------------------------------------
    def _image_bytes(self, image_id: str) -> bytes:
        ctx = current()
        if image_id.startswith("UPLOAD-"):
            if image_id not in ctx.uploads:
                raise KeyError(f"No uploaded image {image_id} in this request")
            return ctx.uploads[image_id]
        art = self.catalogue.items.get(image_id)
        if art is None or art.category != "field_panel":
            raise KeyError(f"{image_id} is not a field panel capture")
        return self.catalogue.path(image_id).read_bytes()

    def analyze_panel_image(self, image_id: str) -> dict:
        ctx = current()
        data = self._image_bytes(image_id)
        reading, info = read_panel(data, self.s.ocr_cache_dir)
        vision, note = None, ""
        if self.vision_llm is not None:
            try:
                vision = vision_read(self.vision_llm, data)
            except Exception as exc:  # noqa: BLE001 - quota / safety block -> OCR only, recorded
                note = f"vision cross-check unavailable ({type(exc).__name__})"
        cc = cross_check(reading, vision)
        if note:
            cc["note"] = note
        analysis = PanelAnalysis(image_id, reading.model_dump(), cc, {k: info[k] for k in ("engine", "mean_confidence")})
        ctx.images[image_id] = analysis.as_dict()
        ctx.evidence_ids.add(image_id)
        ctx.evidence_text.append(json.dumps(reading.model_dump()))
        if reading.reported_site:
            ctx.evidence_ids.add(reading.reported_site)
        catalogue_site = self.catalogue.items[image_id].site_id if image_id in self.catalogue.items else None
        out = analysis.as_dict()
        out["catalogue_site_id"] = catalogue_site
        # Photo vs site register (TG-08): a conflict is reported, with the rule that governs it.
        site_id = reading.reported_site or catalogue_site
        site = self.tables.site(site_id) if site_id else None
        if site and reading.equipment_model and site["equipment_model"] != reading.equipment_model:
            ctx.sites[site["site_id"]] = site
            ctx.evidence_ids.add(site["site_id"])
            out["model_conflict"] = {"site_id": site["site_id"], "photo_model": reading.equipment_model,
                                     "register_model": site["equipment_model"],
                                     "rule": self._attach_rules("TG-08", "EM-01")}
        return out

    def search_artifacts(self, query: str = "", equipment_model: str | None = None, category: str | None = None,
                         site_id: str | None = None) -> dict:
        hits = self.catalogue.search(query, equipment_model, category, site_id)
        current().evidence_ids |= {h["artifact_id"] for h in hits}
        return {"results": hits, "note": "Catalogue metadata omits each panel's warning and reading - "
                                         "use analyze_panel_image to read them."}

    def get_reference_diagram(self, artifact_id: str) -> dict:
        ctx = current()
        art = self.catalogue.items.get(artifact_id)
        if art is None or art.category != "reference_diagram":
            raise KeyError(f"{artifact_id} is not a reference diagram")
        _, info = read_panel(self.catalogue.path(artifact_id).read_bytes(), self.s.ocr_cache_dir)
        printed = info["lines"]  # field labels printed on the diagram (OCR, cached)
        if artifact_id not in ctx.diagrams:
            ctx.diagrams.append(artifact_id)
        ctx.evidence_ids.add(artifact_id)
        ctx.evidence_text.append(" ".join(printed))
        return {**art.public(), "printed_labels": printed,
                "shown_to_user": True,
                "note": "Reference diagram: shows where fields are, not the current condition of any unit (TG-07)."}

    # --- structured data -------------------------------------------------------------------
    def describe_tables(self) -> dict:
        return {"tables": self.tables.describe()}

    def query_table(self, table: str, filters: dict[str, str] | None = None, search: str | None = None,
                    date_from: str | None = None, date_to: str | None = None, columns: list[str] | None = None,
                    sort_by: str | None = None, descending: bool = False, limit: int = 20,
                    group_by: str | None = None) -> dict:
        ctx = current()
        res = self.tables.query(table, filters, search, date_from, date_to, columns, sort_by, descending, limit, group_by)
        for row in res.get("rows", []):
            if table == "incident_history" and row.get("incident_id"):
                ctx.incidents[row["incident_id"]] = row
                ctx.evidence_ids.add(row["incident_id"])
            if table == "site_register" and row.get("site_id"):
                ctx.sites[row["site_id"]] = row
            if row.get("site_id"):
                ctx.evidence_ids.add(row["site_id"])
            ctx.evidence_text.append(json.dumps(row))
        if table == "incident_history" and not res.get("rows") and not group_by:
            res["note"] = ("No matching record exists in the supplied dataset. This does not mean the event never "
                           "occurred (TG-06).")
        if table == "incident_history":
            res["rule"] = self._attach_rules("TG-06")  # the lookup rule being applied, citable
        return res

    # --- LangChain tools ----------------------------------------------------------------------
    def build(self, names: list[str] | None = None) -> list[StructuredTool]:
        spec = {
            "search_knowledge": (self.search_knowledge, _SearchArgs,
                                 "Search the equipment manual, troubleshooting guide and safety SOP (advanced hybrid "
                                 "search + reranking). Returns sections with section_id and chunk_id to cite."),
            "analyze_panel_image": (self.analyze_panel_image, _ImageArgs,
                                    "Read a field panel image: model label, warning code, measured value, advisory "
                                    "indicator, reported site (OCR, cross-checked by a vision model)."),
            "search_artifacts": (self.search_artifacts, _ArtifactSearchArgs,
                                 "Search the artifact catalogue (reference diagrams and field panel captures)."),
            "get_reference_diagram": (self.get_reference_diagram, _DiagramArgs,
                                      "Fetch an original reference diagram (DIAG-*) and show it to the user; returns "
                                      "the field labels printed on it."),
            "describe_tables": (self.describe_tables, None,
                                "List the CSV tables (site_register, incident_history): columns, row counts, example values."),
            "query_table": (self.query_table, _QueryArgs,
                            "Query a CSV table with exact filters / free-text search / date range / sort / group_by. "
                            "Use site_register for a site's recorded model; incident_history for past incidents."),
        }
        out = []
        for name, (fn, schema, desc) in spec.items():
            if names and name not in names:
                continue
            kwargs = {"args_schema": schema} if schema else {}
            out.append(StructuredTool.from_function(_recorded(name, fn), name=name, description=desc, **kwargs))
        return out
