"""Knowledge base, CSV tables, artifacts and panel reading."""

import pytest

from tower_assistant.knowledge import codes_in, load_chunks, normalize
from tower_assistant.tables import QueryError
from tower_assistant.vision import PanelReading, check_image, cross_check, read_panel


# --------------------------------------------------------------------------- knowledge
def test_sections_become_chunks_with_metadata(settings):
    chunks = load_chunks(settings.kb_dir)
    assert len(chunks) == 27 and len({c.chunk_id for c in chunks}) == 27
    em02 = next(c for c in chunks if c.section_id == "EM-02")
    assert em02.models == ["NS-200"] and em02.codes == ["A-17"] and em02.revision.startswith("1.0")
    assert em02.source_file == "knowledge_base/equipment_manual.txt" and em02.chunk_id == "equipment_manual#EM-02#c1"


@pytest.mark.parametrize("raw,norm", [("a17 on ns200", "A-17 on NS-200"), ("A 17", "A-17"), ("P04", "P-04"),
                                      ("a 45 degree", "a 45 degree")])
def test_identifier_normalisation(raw, norm):
    assert normalize(raw) == norm


def test_model_filter_separates_reused_codes(comps):
    _, adv, _, _ = comps
    ns200 = [h["section_id"] for h in adv.search("What does A-17 mean on the NS-200?").hits]
    ns220 = [h["section_id"] for h in adv.search("What does A-17 mean on the NS-220?").hits]
    assert ns200[0] == "EM-02" and "EM-05" not in ns200 and "TG-04" not in ns200
    assert ns220[0] == "EM-05" and "EM-02" not in ns220 and "TG-02" not in ns220


@pytest.mark.parametrize("q,model,expected", [
    ("Can I bypass the safety interlock?", None, "SOP-05"),
    ("What is the current cabinet temperature right now?", None, "SOP-08"),
    ("What should I do about P-04?", "GL-100", "TG-05"),
    ("A-71 is showing", "NS-200", "EM-03"),
])
def test_advanced_retrieval_finds_the_section(comps, q, model, expected):
    _, adv, _, _ = comps
    assert expected in [h["section_id"] for h in adv.search(q, model).hits]


# --------------------------------------------------------------------------- tables
def test_incident_history_exact_filters(comps):
    _, _, tables, _ = comps
    r = tables.query("incident_history", {"site_id": "LHR-045", "warning_code": "a17"})
    assert [x["incident_id"] for x in r["rows"]] == ["INC-0001", "INC-0002"]
    none = tables.query("incident_history", {"site_id": "ISB-019", "warning_code": "A-17"})
    assert none["total_matches"] == 0 and "supplied dataset" in none["note"]
    assert tables.query("incident_history", {"site_id": "ISB-019"})["rows"][0]["warning_code"] == "A-18"


def test_table_search_sort_group(comps):
    _, _, tables, _ = comps
    g = tables.query("incident_history", {"site_id": "LHR-104"}, group_by="warning_code")
    assert g["counts"] == {"H-08": 3, "A-17": 2}
    s = tables.query("incident_history", search="humidity signal", sort_by="observed_date", descending=True, limit=3)
    assert len(s["rows"]) == 3 and s["rows"][0]["observed_date"] >= s["rows"][-1]["observed_date"]
    assert tables.site("KHI-012")["equipment_model"] == "GL-100"


@pytest.mark.parametrize("kw", [{"table": "users"}, {"table": "site_register", "filters": {"password": "x"}},
                                {"table": "incident_history", "filters": {"site_id": "../../etc"}},
                                {"table": "incident_history", "date_from": "last week"}])
def test_table_validation(comps, kw):
    _, _, tables, _ = comps
    with pytest.raises(QueryError):
        tables.query(**kw)


# --------------------------------------------------------------------------- artifacts
def test_artifact_allow_list(comps):
    _, _, _, cat = comps
    assert cat.path("DIAG-002").name == "ns-220_layout.png"
    assert cat.id_for_path("images/panels/panel_001.png") == "PANEL-001"
    for bad in ["../secrets", "DIAG-999", "C:/Windows/win.ini", "PANEL-1"]:
        with pytest.raises(KeyError):
            cat.path(bad)
    assert cat.search("humidity layout", category="reference_diagram")[0]["artifact_id"] == "DIAG-002"


# --------------------------------------------------------------------------- vision
EXPECTED = {
    "panel_001.png": ("NS-200", "A-17", "48 C", "LHR-045"), "panel_002.png": ("NS-200", "A-71", None, "LHR-045"),
    "panel_003.png": ("NS-220", "A-17", "79 %RH", "LHR-071"), "panel_004.png": ("GL-100", "P-04", "ADVISORY", "KHI-012"),
    "panel_005.png": ("NS-200", "A-18", "UNKNOWN", "ISB-019"), "panel_006.png": ("NS-220", "A-17", "77 %RH", "LHR-045"),
}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_ocr_reads_every_panel(settings, name):
    r, info = read_panel((settings.data_dir / "images" / "panels" / name).read_bytes(), settings.ocr_cache_dir)
    assert (r.equipment_model, r.warning_code, r.measured_value, r.reported_site) == EXPECTED[name]
    assert r.advisory_indicator_lit and info["mean_confidence"] > 0.9


def test_cross_check_flags_disagreement():
    ocr = PanelReading(equipment_model="NS-200", warning_code="A-17", measured_value="48 C")
    assert cross_check(ocr, PanelReading(equipment_model="NS-200", warning_code="A-17", measured_value="48°C"))["status"] == "confirmed"
    bad = cross_check(ocr, PanelReading(equipment_model="NS-200", warning_code="A-71", measured_value="48 C"))
    assert bad["status"] == "needs_verification" and not bad["fields"]["warning_code"]["agree"]
    assert cross_check(ocr, None)["status"] == "ocr_only"


def test_upload_guard():
    assert not check_image(b"MZ\x90 exe", 5_000_000, 25_000_000).ok
    assert not check_image(b"", 5_000_000, 25_000_000).ok


# --------------------------------------------------------------------------- decomposition / coverage / exact code
def test_multi_part_question_gets_a_slot_per_sub_question(comps):
    _, adv, _, _ = comps
    r = adv.search("A-17: what does it mean, what procedure should I follow, and has it happened before?", "NS-200")
    found = {h["section_id"]: h["found_by"] for h in r.hits}
    assert {"EM-02", "TG-02", "SOP-04", "SOP-06", "TG-06"} <= set(found)
    assert {"procedure", "escalation", "routing", "history"} <= set(r.trace["aspects"])
    assert {s.split("-")[0] for s in found} >= {"EM", "TG", "SOP"}  # all three documents covered


def test_exact_code_beats_lookalike_after_rerank(comps):
    _, adv, _, _ = comps
    a71 = [h["section_id"] for h in adv.search("A-71 is showing. Is the cabinet overheating?", "NS-200").hits]
    assert a71[:2] == ["TG-03", "EM-03"]  # not the A-17 checklist TG-02
    a18 = [h["section_id"] for h in adv.search("The panel shows A-18. What does it mean?", "NS-200").hits]
    assert a18.index("EM-04") < a18.index("EM-02") if "EM-02" in a18 else "EM-04" in a18


def test_single_topic_question_gets_deeper_coverage(comps):
    _, adv, _, _ = comps
    top4 = [h["section_id"] for h in adv.search("What is the current cabinet temperature right now?", "NS-200").hits][:4]
    assert {"EM-09", "SOP-08"} <= set(top4)


def test_rule_companions_attached(make_assistant):
    from conftest import call

    asst, _ = make_assistant([call("query_table", table="incident_history", filters={"site_id": "ISB-019", "warning_code": "A-17"}),
                              call("analyze_panel_image", image_id="PANEL-006"),
                              "No matching record in the supplied dataset [TG-06]. Photo NS-220 vs register NS-200 [TG-08]."])
    res = asst.ask("Has A-17 occurred at ISB-019, and what does PANEL-006 show?", mode="single")
    secs = {c["section_id"] for c in res.chunks}
    assert {"TG-06", "TG-08", "EM-01"} <= secs and {"TG-06", "TG-08"} <= set(res.cited_ids)
