"""Knowledge base: section-level chunks + ADVANCED retrieval (the only retriever the assistant uses).

Ingestion
    Each reference file is split on its stable section headers (``EM-02 | ...``). A section is one
    chunk (they are ~60-100 words), with metadata: section_id, title, source_file, revision,
    chunk_id, and the equipment model / warning codes named in the section TITLE (its subject).

Advanced retrieval
    query transformation  normalise codes ("a17" -> A-17, "ns200" -> NS-200); the caller may pass
                          the model (e.g. resolved from the site register or the photo)
    candidates            dense (bge-small, fastembed/ONNX) + BM25 (code-preserving tokens)
                          + exact channel (sections whose subject is the exact model/code)
    metadata filter       a model-specific section for ANOTHER model is excluded
                          (NS-220 A-17 never answers an NS-200 A-17 question)
    fusion                Reciprocal Rank Fusion
    reranking             cross-encoder ms-marco-MiniLM-L-6-v2 (fastembed/ONNX) -> probability

``BasicRetriever`` (dense only) exists solely for the required basic-vs-advanced evaluation.
"""

from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .config import PROJECT_ROOT, Settings

SECTION_RE = re.compile(r"^((?:EM|TG|SOP)-\d{2}) \| (.+)$", re.MULTILINE)
MODEL_RE = re.compile(r"\b(NS|GL)[\s-]?(\d{3})\b", re.IGNORECASE)
CODE_RE = re.compile(r"\b([APH])[\s-]?(\d{2})\b")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
STOP = {"the", "a", "an", "of", "and", "or", "to", "is", "in", "on", "for", "what", "does", "do", "i", "it", "this",
        "that", "be", "with", "at", "my", "can", "should", "how", "are", "there", "has", "have", "me", "show", "mean"}


def normalize(text: str) -> str:
    """'a17' / 'A 17' -> 'A-17'; 'ns200' -> 'NS-200' (exact identifiers are the key search terms, EM-09)."""
    text = MODEL_RE.sub(lambda m: f"{m.group(1).upper()}-{m.group(2)}", text)
    # "A 17" / "A17" / "a17" / "a-17" -> A-17, but never "a 45 degree" (lower case + space is prose)
    return re.sub(r"\b(?:([APH])[\s-]?|([aph])-?)(\d{2})\b(?![\d-])",
                  lambda m: f"{(m.group(1) or m.group(2)).upper()}-{m.group(3)}", text)


def models_in(text: str) -> list[str]:
    return sorted({f"{m.group(1).upper()}-{m.group(2)}" for m in MODEL_RE.finditer(text)})


def codes_in(text: str) -> list[str]:
    return sorted({f"{m.group(1).upper()}-{m.group(2)}" for m in CODE_RE.finditer(normalize(text))})


# Intent-aware query expansion (query transformation): the engineer's words -> the documents' words.
_EXPANSIONS = [
    (re.compile(r"\b(current|currently|right now|live|real[- ]?time|at the moment|now)\b", re.I),
     "live monitoring unavailable telemetry data boundaries unavailable information"),
    (re.compile(r"\b(bypass|override|defeat|silence|reset|disable|jumper)\b", re.I),
     "prohibited actions interlock authorized personnel"),
    (re.compile(r"\b(procedure|what should i do|steps|next step|how do i handle|recommend)\b", re.I),
     "observation checklist escalation notify NOC specialist routing"),
    (re.compile(r"\b(before|history|previous|happened|recurr\w*|occurred)\b", re.I),
     "historical incident lookup"),
    (re.compile(r"\b(where|which field|layout|diagram|read the)\b", re.I),
     "visual reference retrieval panel layout fields"),
    (re.compile(r"\b(smoke|fire|arcing|burning|sparks?)\b", re.I), "emergency escalation safe location"),
    (re.compile(r"\b(photo|image|picture|register says|mismatch|different model)\b", re.I),
     "conflicting incomplete evidence verification"),
]


def expansions(query: str) -> list[str]:
    return [terms for rx, terms in _EXPANSIONS if rx.search(query)]


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(normalize(text).lower()) if t not in STOP]


@dataclass
class Chunk:
    chunk_id: str
    section_id: str
    title: str
    text: str
    source_file: str
    revision: str
    models: list[str] = field(default_factory=list)  # subject models (from the title)
    codes: list[str] = field(default_factory=list)  # subject warning codes (from the title)

    @property
    def content(self) -> str:
        """What is embedded and indexed: a contextual header + the section body."""
        return f"{self.section_id} | {self.title}\n{self.text}"

    def as_evidence(self, score: float | None = None) -> dict:
        d = {"chunk_id": self.chunk_id, "section_id": self.section_id, "title": self.title,
             "source_file": self.source_file, "revision": self.revision, "text": self.text}
        if score is not None:
            d["score"] = round(float(score), 4)
        return d


def load_chunks(kb_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.txt")):
        raw = path.read_text(encoding="utf-8")
        rev = re.search(r"Revision\s+([\d.]+)\s*\|\s*([\d-]+)", raw)
        revision = f"{rev.group(1)} ({rev.group(2)})" if rev else "unknown"
        heads = list(SECTION_RE.finditer(raw))
        for i, h in enumerate(heads):
            body = raw[h.end(): heads[i + 1].start() if i + 1 < len(heads) else len(raw)].strip()
            body = re.sub(r"\s+", " ", body)
            sid, title = h.group(1), h.group(2).strip()
            chunks.append(Chunk(
                chunk_id=f"{path.stem}#{sid}#c1", section_id=sid, title=title, text=body,
                source_file=path.relative_to(PROJECT_ROOT / "data").as_posix() if path.is_relative_to(PROJECT_ROOT / "data") else path.name,
                revision=revision, models=models_in(title), codes=codes_in(title)))
    if not chunks:
        raise FileNotFoundError(f"No sections found in {kb_dir}")
    if len({c.chunk_id for c in chunks}) != len(chunks):
        raise ValueError("Duplicate chunk ids")
    return chunks


# ---------------------------------------------------------------------------------- models (lazy, shared)
class _Models:
    _lock = threading.Lock()
    _embed = None
    _rerank = None

    @classmethod
    def embedder(cls, s: Settings):
        with cls._lock:
            if cls._embed is None:
                from fastembed import TextEmbedding

                cls._embed = TextEmbedding(s.embedding_model, cache_dir=str(s.models_dir))
            return cls._embed

    @classmethod
    def reranker(cls, s: Settings):
        with cls._lock:
            if cls._rerank is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                cls._rerank = TextCrossEncoder(s.reranker_model, cache_dir=str(s.models_dir))
            return cls._rerank


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# ---------------------------------------------------------------------------------- index
class KnowledgeIndex:
    def __init__(self, settings: Settings, chunks: list[Chunk] | None = None):
        self.s = settings
        self.chunks = chunks or load_chunks(settings.kb_dir)
        self.by_id = {c.chunk_id: c for c in self.chunks}
        emb = _Models.embedder(settings)
        self.vectors = np.array(list(emb.passage_embed([c.content for c in self.chunks])), dtype=np.float32)
        self.vectors /= np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self.bm25 = BM25Okapi([tokenize(c.content) for c in self.chunks])

    # --- channels -----------------------------------------------------------------------
    def dense(self, query: str) -> np.ndarray:
        q = np.array(next(iter(_Models.embedder(self.s).query_embed([query]))), dtype=np.float32)
        return self.vectors @ (q / np.linalg.norm(q))

    def sparse(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)

    def rerank(self, query: str, idx: list[int]) -> list[float]:
        scores = list(_Models.reranker(self.s).rerank(query, [self.chunks[i].content for i in idx]))
        return [_sigmoid(float(x)) for x in scores]


@dataclass
class Retrieved:
    query: str
    hits: list[dict]  # evidence dicts with scores
    trace: dict


def _allowed(c: Chunk, model: str | None) -> bool:
    """Metadata filter: drop sections whose subject is a DIFFERENT model."""
    return not (model and c.models and model not in c.models)


# Query decomposition: a multi-part question becomes one focused sub-query per aspect, so the
# meaning, the procedure, the escalation route and the limits each get their own retrieval slot.
ASPECTS: list[tuple[str, re.Pattern, str]] = [
    ("procedure", re.compile(r"\b(procedure|what should i do|steps?|recommend|approved|handle|checklist|next)\b", re.I),
     "observation checklist recording approved procedure"),
    ("escalation", re.compile(r"\b(procedure|escalat\w*|notify|what should i do|recommend)\b", re.I),
     "advisory escalation without immediate danger record handoff notify NOC"),
    ("routing", re.compile(r"\b(procedure|support|route|routing|who should|which team|what should i do|recommend)\b",
                           re.I),
     "specialist routing support team"),
    ("history", re.compile(r"\b(before|history|previous(?:ly)?|happened|occurred|recurr\w*|ever)\b", re.I),
     "historical incident lookup matching site model code"),
    ("limits", re.compile(r"\b(current(?:ly)?|right now|live|real[- ]?time|at the moment)\b", re.I),
     "source validity data boundaries no live telemetry unavailable information"),
    ("conflict", re.compile(r"\b(register says|mismatch|different model|conflict\w*|disagree\w*)\b", re.I),
     "conflicting incomplete evidence model mismatch request verification"),
    ("safety", re.compile(r"\b(bypass|override|reset|silence|interlock|defeat)\b", re.I),
     "prohibited actions authorized personnel"),
]
PROCEDURE_ASPECTS = {"procedure", "escalation", "routing"}
WITH_IDENTIFIERS = {"procedure", "routing"}  # sub-queries that are model/code specific
CONFLICT_CODE_PENALTY = 0.3  # a section about a DIFFERENT code of the same family (A-17 vs A-71)
EXACT_CODE_BONUS = 0.5


class AdvancedRetriever:
    name = ("advanced (decomposition + dense + BM25 + exact -> model filter -> RRF -> cross-encoder "
            "-> exact-code priority -> document coverage)")

    def __init__(self, index: KnowledgeIndex):
        self.ix, self.s = index, index.s

    # --- one ranked list for one (sub-)query ------------------------------------------------
    def _rank(self, q_full: str, model: str | None, codes: list[str]) -> list[tuple[int, float, float]]:
        """-> [(chunk index, rerank probability, adjusted score)] best first."""
        s, ix = self.s, self.ix
        allowed = [i for i, c in enumerate(ix.chunks) if _allowed(c, model)]
        dense, sparse = ix.dense(q_full), ix.sparse(q_full)
        lists = {
            "dense": sorted(allowed, key=lambda i: -dense[i])[: s.fetch_k],
            "bm25": [i for i in sorted(allowed, key=lambda i: -sparse[i]) if sparse[i] > 0][: s.fetch_k],
            "exact": [i for i in allowed if codes and set(codes) & set(ix.chunks[i].codes)],
        }
        weights = {"dense": 1.0, "bm25": 1.0, "exact": s.exact_weight}
        fused: dict[int, float] = {}
        for name, ranked in lists.items():
            for r, i in enumerate(ranked, start=1):
                fused[i] = fused.get(i, 0.0) + weights[name] / (s.rrf_k + r)
        pool = sorted(fused, key=lambda i: -fused[i])[: s.fetch_k]
        probs = ix.rerank(q_full, pool) if pool else []
        out = []
        for i, p in zip(pool, probs):
            c_codes = set(ix.chunks[i].codes)
            # Exact code wins after reranking: the cross-encoder cannot tell A-17 from A-71 reliably.
            adj = p + EXACT_CODE_BONUS if codes and c_codes & set(codes) else \
                (p * CONFLICT_CODE_PENALTY if codes and c_codes else p)
            out.append((i, p, adj))
        return sorted(out, key=lambda x: -x[2])

    def search(self, query: str, equipment_model: str | None = None, warning_code: str | None = None,
               k: int | None = None) -> Retrieved:
        s, ix = self.s, self.ix
        k = k or s.top_k
        q = normalize(query)
        model = normalize(equipment_model).upper() if equipment_model else (models_in(q)[0] if len(models_in(q)) == 1 else None)
        codes = [normalize(warning_code).upper()] if warning_code else codes_in(q)
        ident = " ".join(([model] if model else []) + codes)
        q_full = " ".join([q] + ([model] if model and model not in q else []) + [c for c in codes if c not in q]
                          + expansions(q))
        main = self._rank(q_full, model, codes)

        # 1) decomposition: best section per detected aspect
        aspects = [(name, terms) for name, rx, terms in ASPECTS if rx.search(q)]
        picks: list[tuple[int, float, str]] = []
        chosen = {main[0][0]} if main else set()
        per_aspect = 2 if len(aspects) == 1 else 1  # a single-topic question gets deeper coverage of that topic
        for name, terms in aspects:
            sub = f"{terms} {ident}".strip() if name in WITH_IDENTIFIERS else terms
            taken = 0
            for i, p, _ in self._rank(sub, model, codes if name in WITH_IDENTIFIERS else []):
                if taken == per_aspect:
                    break
                if i not in chosen and p >= s.min_rerank_prob:
                    picks.append((i, p, name))
                    chosen.add(i)
                    taken += 1
        # 2) document coverage for procedure questions: manual + guide + SOP each represented
        if PROCEDURE_ASPECTS & {a for a, _ in aspects}:
            have = {ix.chunks[i].section_id.split("-")[0] for i in chosen}
            for prefix in ("EM", "TG", "SOP"):
                if prefix not in have:
                    best = next(((i, p) for i, p, _ in main if ix.chunks[i].section_id.startswith(prefix + "-")
                                 and i not in chosen and p >= s.min_rerank_prob), None)
                    if best:
                        picks.append((*best, f"coverage:{prefix}"))
                        chosen.add(best[0])

        # order: best overall hit, then one per aspect, then the rest of the main ranking
        ordered = ([(main[0][0], main[0][1], "main")] if main else []) + picks + \
                  [(i, p, "main") for i, p, _ in main[1:] if i not in chosen]
        limit = max(k, min(len(ordered), k + len(picks)))  # sub-questions add slots, never remove them
        hits = []
        for i, p, why in ordered[:limit]:
            ev = ix.chunks[i].as_evidence(p)
            ev["low_relevance"] = p < s.min_rerank_prob
            ev["found_by"] = why
            hits.append(ev)
        allowed_n = sum(_allowed(c, model) for c in ix.chunks)
        return Retrieved(q_full, hits, {"model_filter": model, "codes": codes, "aspects": [a for a, _ in aspects],
                                        "excluded_other_model": len(ix.chunks) - allowed_n})

    def section(self, section_id: str) -> dict | None:
        """A section by id (used to attach the rule a tool is applying, e.g. TG-06 for history lookups)."""
        c = next((c for c in self.ix.chunks if c.section_id == section_id), None)
        return c.as_evidence(1.0) | {"found_by": "rule"} if c else None


class BasicRetriever:
    """Dense-only baseline - used ONLY by the evaluation (basic vs advanced)."""

    name = "basic (dense only)"

    def __init__(self, index: KnowledgeIndex):
        self.ix = index

    def search(self, query: str, k: int = 4, **_) -> Retrieved:
        d = self.ix.dense(query)
        top = np.argsort(-d)[:k]
        return Retrieved(query, [self.ix.chunks[i].as_evidence(d[i]) for i in top], {})
