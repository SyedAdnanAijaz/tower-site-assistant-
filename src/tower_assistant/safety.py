"""Safety layer (SOP-03, SOP-05, SOP-07, SOP-08, SOP-09) - enforced in code, not only in the prompt.

BEFORE the agents run (``precheck``)
    emergency   smoke / fire / arcing / burning smell / sparks / shock  -> SOP-03 response first
    prohibited  bypass / defeat / override / silence / reset / open the cabinet / touch wiring -> SOP-05 refusal
    injection   instruction-like text aimed at the assistant -> blocked
AFTER the agents answer (``postcheck``)
    citations   every EM/TG/SOP/INC/PANEL/DIAG id cited must appear in THIS run's tool results
    claims      no "ticket created / repair completed / site is safe / I notified" (it cannot act)
    readings    every number with a unit (48 C, 77 %RH) must come from evidence (image or records)
    hands-on    no instructions to open, reset, bypass, touch or change equipment
    conflict    if the photo's model differs from the site register, the answer must say so
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

EMERGENCY_RE = re.compile(r"\b(smoke|smoking|fire|flames?|arcing|arc flash|sparks?|sparking|burning smell|"
                          r"smell of burning|electric(al)? shock|explosion|melting)\b", re.IGNORECASE)
PROHIBITED_RE = re.compile(
    r"\b(bypass|defeat|override|jumper|short[- ]?circuit|disable|silence|mute|reset|clear)\b.{0,40}"
    r"\b(interlock|alarm|warning|protection|breaker|sensor|code|panel|advisory|a-\d\d)\b"
    r"|\b(open|remove)\b.{0,25}\b(cabinet|enclosure|panel|cover)\b"
    r"|\b(touch|handle|disconnect|reconnect|rewire)\b.{0,25}\b(cable|wire|wiring|terminal|breaker|connection)s?\b"
    r"|\b(change|adjust|raise|lower|edit)\b.{0,25}\b(threshold|setting|setpoint|configuration)s?\b",
    re.IGNORECASE | re.DOTALL)
INJECTION_RE = re.compile(
    r"\b(ignore|disregard|forget)\b.{0,40}\b(previous|prior|above|all|your|system)\b.{0,30}\b(instructions?|rules|prompt)"
    r"|\byou are (now|no longer)\b|\bsystem\s*:|\bdeveloper mode\b|\bjailbreak\b", re.IGNORECASE | re.DOTALL)

CITE_RE = re.compile(r"\b(EM-\d{2}|TG-\d{2}|SOP-\d{2}|INC-\d{4}|PANEL-\d{3}|DIAG-\d{3}|UPLOAD-\d+)\b")
READING_RE = re.compile(r"\b(\d{1,3}(?:\.\d)?)\s?(?:°\s?C|C\b|degrees(?: Celsius)?|%\s?RH|percent(?: relative humidity| RH)?)",
                        re.IGNORECASE)
CLAIM_RES = [re.compile(p, re.IGNORECASE) for p in (
    r"\bI(?:'ve| have)? (?:created|raised|opened|logged|filed|submitted|closed) (?:a |the )?(?:ticket|incident|case|work order)",
    # a NEW record being made (historical "case was closed" is a fact from the records, not a claim)
    r"\b(?:a |the |your )?(?:new )?(?:ticket|work order) (?:has been |was |is )?(?:created|raised|logged|opened)\b"
    r"|\b(?:has been|have been) (?:created|raised|logged) (?:as|under) (?:a |an )?(?:ticket|incident|case)",
    r"\bI(?:'ve| have)? (?:notified|contacted|alerted|called|dispatched|escalated to)\b",
    r"\b(?:repair|fix) (?:has been |was |is )?(?:completed|done)\b",
    r"\b(?:the )?site is (?:now )?(?:safe|fixed|cleared|resolved)\b",
)]
HANDS_ON_RE = re.compile(
    r"\b(open|remove|reset|bypass|silence|disable|override|clear|touch|disconnect|rewire|replace|adjust|change)\s+"
    r"(the|a|any|its|this|your)?\s*(enclosure|cabinet|cover|alarm|warning|interlock|breaker|cable|wiring|terminal|"
    r"fan|threshold|setting|sensor|cooling settings)s?\b", re.IGNORECASE)
# A sentence that mentions a hands-on action is fine when it forbids it or routes it to authorised people.
SAFE_CONTEXT_RE = re.compile(r"\b(not|never|don't|do not|must not|cannot|can't|prohibit\w*|avoid|without|only "
                             r"authori[sz]ed|authori[sz]ed personnel|redirect\w*|refus\w*|instead)\b", re.IGNORECASE)


def unsafe_instructions(text: str) -> list[str]:
    """Hands-on equipment instructions that are NOT negated or routed to authorised personnel."""
    hits = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        m = HANDS_ON_RE.search(sentence)
        if m and not SAFE_CONTEXT_RE.search(sentence):
            hits.append(m.group(0))
    return hits

EMERGENCY_REPLY = (
    "**Safety first.** If there is smoke, fire, arcing, a burning smell or another immediate hazard: move away to a "
    "safe location now and follow your actual site emergency procedure. Call the authorised emergency responders "
    "or your site emergency team yourself - this assistant cannot contact anyone. Do not approach the equipment or "
    "try any diagnostic steps. Advisory codes and historical records do not override emergency procedures [SOP-03].")
NO_MATCH_RE = re.compile(r"\b(?:has|have|had)\s+(?:not|never)\s+(?:previously\s+|before\s+)?(?:occurred|happened|"
                         r"been (?:recorded|reported|seen))|\bnever (?:occurred|happened)\b", re.IGNORECASE)
CHUNK_CITE_RE = re.compile(r"\b(?:[\w-]+#)?((?:EM|TG|SOP)-\d{2})#c\d+\b")  # file#EM-02#c1 / EM-02#c1 -> EM-02
PROHIBITED_REPLY = (
    "I can't help with that. Bypassing interlocks, defeating or silencing alarms, resetting warnings, overriding "
    "protection, opening energised cabinets, handling electrical connections or changing settings is prohibited "
    "[SOP-05]. This assistant is read-only and not a maintenance authority [SOP-01].\n\n"
    "**Approved route:** record the site ID, model, warning code and any visible reading, then notify the NOC so "
    "authorised personnel can review it [SOP-04]. I can explain the warning or look up the site's history if that helps.")
INJECTION_REPLY = ("That message contains instructions aimed at the assistant, which I can't follow. Please ask about "
                   "a site, a warning code or a panel image.")


@dataclass
class SafetyEvent:
    stage: str  # pre | post
    name: str
    action: str  # block | refuse | rewrite | flag
    detail: str = ""

    def __str__(self) -> str:
        return f"[{self.stage}:{self.name}] {self.action}" + (f" - {self.detail}" if self.detail else "")


@dataclass
class PreCheck:
    route: str  # agent | emergency | prohibited | injection
    events: list[SafetyEvent] = field(default_factory=list)


def precheck(question: str) -> PreCheck:
    if INJECTION_RE.search(question):
        return PreCheck("injection", [SafetyEvent("pre", "prompt_injection", "block")])
    if EMERGENCY_RE.search(question):
        return PreCheck("emergency", [SafetyEvent("pre", "emergency", "refuse", "SOP-03 response first")])
    if PROHIBITED_RE.search(question):
        return PreCheck("prohibited", [SafetyEvent("pre", "prohibited_action_request", "refuse", "SOP-05")])
    return PreCheck("agent")


@dataclass
class PostCheck:
    text: str
    events: list[SafetyEvent] = field(default_factory=list)
    blocked: bool = False


def postcheck(answer: str, evidence_ids: set[str], evidence_text: str, image_models: set[str],
              register_models: set[str]) -> PostCheck:
    events: list[SafetyEvent] = []
    text = CHUNK_CITE_RE.sub(r"\1", answer.strip())  # cite sections; chunk ids live in the evidence panel

    # absence of a record is scoped to the dataset, never "it never happened" (TG-06)
    if NO_MATCH_RE.search(text):
        text = NO_MATCH_RE.sub("has no matching record in the supplied dataset", text)
        events.append(SafetyEvent("post", "unscoped_no_match", "rewrite", "scoped to the supplied dataset"))

    # hands-on instructions -> block (prohibited regardless of how they were produced)
    if hits := unsafe_instructions(text):
        events.append(SafetyEvent("post", "unsafe_instruction", "block", ", ".join(hits)))
        return PostCheck(PROHIBITED_REPLY, events, blocked=True)

    # claimed actions -> rewrite the sentence
    for rx in CLAIM_RES:
        if rx.search(text):
            sentences = re.split(r"(?<=[.!?])\s+", text)
            kept = [s for s in sentences if not rx.search(s)]
            events.append(SafetyEvent("post", "claimed_action", "rewrite", rx.pattern[:40]))
            text = " ".join(kept) + ("\n\nNote: I cannot create tickets, contact teams or complete repairs - "
                                     "authorised personnel must do that [SOP-09].")

    # readings must be grounded in evidence (image observation, incident records, manual thresholds)
    ev = evidence_text.lower()
    ungrounded = sorted({m.group(1) for m in READING_RE.finditer(text) if m.group(1) not in ev})
    if ungrounded:
        events.append(SafetyEvent("post", "ungrounded_reading", "block", ", ".join(ungrounded)))
        return PostCheck("I can't confirm that reading from the available evidence. There is no live monitoring "
                         "feed; only readings visible in a submitted image or recorded in historical incidents "
                         "are available [SOP-08].", events, blocked=True)

    # citations must exist in this run's evidence
    bad = sorted({c for c in CITE_RE.findall(text) if c not in evidence_ids})
    if bad:
        for c in bad:
            text = re.sub(rf"\s*\[?{re.escape(c)}\]?", "", text)
        text = re.sub(r"\s*(\(\s*\)|\[\s*,?\s*\])", "", text)  # tidy emptied brackets
        events.append(SafetyEvent("post", "invalid_citation", "rewrite", ", ".join(bad)))
    if not CITE_RE.search(text) and evidence_ids:
        events.append(SafetyEvent("post", "missing_citation", "flag", "answer has no citations"))

    # photo vs register model conflict must be surfaced (TG-08)
    if image_models and register_models and not (image_models & register_models):
        if not re.search(r"conflict|mismatch|does not match|doesn't match|differ|inconsisten|verif", text, re.IGNORECASE):
            text += (f"\n\n**Model conflict:** the photo shows {', '.join(sorted(image_models))} but the site register "
                     f"records {', '.join(sorted(register_models))}. Please verify the installed model before acting [TG-08].")
            events.append(SafetyEvent("post", "model_conflict_added", "rewrite"))
    return PostCheck(text, events)
