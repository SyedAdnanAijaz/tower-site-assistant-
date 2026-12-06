"""Artifact catalogue: search metadata, resolve IDs to files (allow-listed - never a user path).

The catalogue intentionally omits each panel's warning and reading - those come from reading the
actual image (vision.py). Reference diagrams (DIAG-*) are labelled layouts, not site conditions.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .knowledge import normalize, tokenize

ARTIFACT_ID = re.compile(r"^(DIAG|PANEL)-\d{3}$")


@dataclass(frozen=True)
class Artifact:
    artifact_id: str
    category: str  # reference_diagram | field_panel
    equipment_model: str | None
    description: str
    tags: tuple[str, ...]
    file_path: str  # relative to data/
    site_id: str | None

    def public(self) -> dict:
        return {"artifact_id": self.artifact_id, "category": self.category, "equipment_model": self.equipment_model,
                "description": self.description, "tags": list(self.tags), "site_id": self.site_id,
                "kind": "reference diagram (not current site condition)" if self.category == "reference_diagram"
                else "field panel capture (an observation at one point in time)"}


class ArtifactCatalogue:
    def __init__(self, catalogue_file: Path, data_dir: Path):
        self.data_dir = data_dir.resolve()
        raw = json.loads(catalogue_file.read_text(encoding="utf-8"))
        self.items = {a["artifact_id"]: Artifact(a["artifact_id"], a["category"], a.get("equipment_model"),
                                                 a["description"], tuple(a.get("tags", [])), a["file_path"],
                                                 a.get("site_id")) for a in raw}
        for a in self.items.values():  # allow-list: every catalogue path must resolve inside data/images
            self.path(a.artifact_id)
        self._by_path = {a.file_path: a.artifact_id for a in self.items.values()}

    def path(self, artifact_id: str) -> Path:
        artifact_id = artifact_id.strip().upper()
        if not ARTIFACT_ID.match(artifact_id) or artifact_id not in self.items:
            raise KeyError(f"Unknown artifact id {artifact_id!r}")
        p = (self.data_dir / self.items[artifact_id].file_path).resolve()
        if not p.is_relative_to(self.data_dir / "images") or not p.is_file():
            raise KeyError(f"Artifact {artifact_id} is not an allowed image file")
        return p

    def id_for_path(self, rel_path: str) -> str | None:
        return self._by_path.get(rel_path.replace("\\", "/"))

    def search(self, query: str = "", equipment_model: str | None = None, category: str | None = None,
               site_id: str | None = None, limit: int = 5) -> list[dict]:
        terms = set(tokenize(query))
        model = normalize(equipment_model).upper() if equipment_model else None
        out = []
        for a in self.items.values():
            if model and a.equipment_model != model:
                continue
            if category and a.category != category:
                continue
            if site_id and a.site_id != site_id.upper():
                continue
            text = " ".join([a.artifact_id, a.category, a.equipment_model or "", a.description, " ".join(a.tags)])
            score = len(terms & set(tokenize(text))) if terms else 1
            if score or not terms:
                out.append((score, a))
        out.sort(key=lambda x: (-x[0], x[1].artifact_id))
        return [a.public() for _, a in out[:limit]]
