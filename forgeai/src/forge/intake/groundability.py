"""Groundability guard: does the corpus actually support what the brief asks?

Per must-answer topic: retrieve candidates, ask the model for evidence judgment,
DETERMINE density code-side from matched chunk IDs — the model never gets to
just assert a number. Unsupported topics are rewritten into the must-refuse
list; the brief gets edited, not vetoed.
"""
from __future__ import annotations

import re

from pydantic import BaseModel, Field

from ..core import Chunk
from ..llm import Harness, StructuredGenError
from ..retrieve import HybridIndex
from ..spec import GroundabilityMap, RequirementsDoc, TopicCoverage


class EvidenceVerdict(BaseModel):
    evidence_found: bool
    matched_chunk_ids: list[str] = Field(default_factory=list)
    reasoning: str = ""


# Synonym equivalence classes: "costs" must match "charged at USD", "stay"
# must match "occupancy". Vocabulary-blind matching once rewrote covered
# topics ("berth change or stay costs") into must-refuse and poisoned the
# agent's refusal policy with its own core scope.
_SYNONYM_CLASSES = [
    {"cost", "costs", "fee", "fees", "charge", "charges", "charged", "price",
     "prices", "pricing", "rate", "rates", "tariff", "tariffs", "due", "dues"},
    {"weather", "wind", "swell", "sea", "wave", "forecast", "conditions",
     "storm", "marine"},
    {"stay", "occupancy", "berthing", "alongside", "turnaround"},
    {"leave", "vacation", "absence", "holiday"},
    {"vessel", "ship", "tanker", "craft"},
    {"schedule", "arrival", "eta", "berth", "berths"},
    {"tug", "tugs", "towage"},
]

# Only LIVE-DATA tools extend groundability: their topics have no document evidence
# by design. calculator/csv_lookup work on document content, so those topics must
# still pass the evidence probe (CSV rows are indexed as chunks too).
_TOOL_TOPICS = {
    "open_meteo": ["weather", "wind", "swell", "sea condition", "forecast",
                   "wave", "sea state", "current condition"],
    "now": ["current date", "today", "how many days", "next vessel",
            "upcoming", "relative"],
}


def _expand(term: str) -> set[str]:
    out = {term}
    for cls in _SYNONYM_CLASSES:
        if term in cls:
            out |= cls
    return out


def _terms_present(terms: list[str], text: str) -> int:
    """How many topic terms appear in text, honoring synonym classes."""
    low = text.lower()
    count = 0
    for t in terms:
        if any(s in low for s in _expand(t)):
            count += 1
    return count


# A computed topic ("order cost including freight") has no sentence that states it.
# With a calculator attached it is supported once its terms are verified in the documents.
_COMPUTED = re.compile(r"\b(costs?|fees?|charges?|prices?|totals?|differences?)\b")


def _tool_backed(topic: str, attached: list[str]) -> str | None:
    low = topic.lower()
    for tool, kws in _TOOL_TOPICS.items():
        if tool in attached and any(re.search(rf"\b{re.escape(k)}\b", low) for k in kws):
            return tool
    return None


# words a topic label adds that no document would ever contain as evidence
_FILLER = {"information", "details", "including", "related", "regarding", "general",
           "specific", "questions", "process", "data", "csv", "pdf", "docx", "xlsx"}


def _topic_terms(topic: str) -> list[str]:
    from ..retrieve.bm25 import tokenize
    return [t for t in tokenize(topic) if len(t) > 2 and t not in _FILLER]


def _corroborate(topic: str, hits: list[tuple[str, float]], index: HybridIndex
                 ) -> tuple[str | None, str | None, bool]:
    """Deterministic evidence check. Returns (chunk_id, snippet, heading_match).

    heading_match=True when a markdown heading in the chunk contains a head
    topic term (synonym classes honored) — near-conclusive structural
    evidence (the corpus has a whole SECTION on this topic)."""
    terms = _topic_terms(topic)
    if not terms:
        return None, None, False
    for cid, _ in hits:
        chunk = index.get_chunk(cid)
        if not chunk:
            continue
        low = chunk.text.lower()
        present = _terms_present(terms, low)
        need = max(2, -(-len(terms) * 3 // 5))
        if present >= min(need, len(terms)):
            # Match headings at start-of-line OR after inline overlap concatenation
            headings = [
                h.lower()
                for h in re.findall(r"(?:^|\s)#{1,3}\s+([^\n#]+)", chunk.text, flags=re.M)
            ]
            heading_hit = any(_terms_present(terms, h) > 0 for h in headings) or (
                len(terms) >= 2 and present == len(terms)
            )
            # quote a window around the first matched term
            first = next((s for t in terms for s in _expand(t) if s in low), terms[0])
            pos = low.find(first)
            start = max(0, pos - 80)
            snippet = chunk.text[start : pos + 160].replace("\n", " ")
            return cid, snippet, heading_hit
    return None, None, False


def _embed_query(harness: Harness, index: HybridIndex, text: str) -> list[float] | None:
    if not index._dense_ready or not harness.backend.available():
        return None
    try:
        return harness.backend.embed([text])[0]
    except Exception:
        return None


def _ask_verdict(harness: Harness, prompt: str, stage: str, sha: str) -> EvidenceVerdict:
    """Unusable model output counts as 'no evidence' — the guard fails closed."""
    try:
        return harness.ask_json(EvidenceVerdict, prompt, stage=stage, prompt_sha=sha)
    except StructuredGenError:
        return EvidenceVerdict(evidence_found=False, reasoning="model output unusable")


class _Quote(BaseModel):
    question: str = ""
    sentence: str = ""


def _quoted_evidence(harness: Harness, topic: str, chunks: list[Chunk]) -> tuple[str, str] | None:
    """Second chance for a topic the model rejected. "Duration of permits" was refused
    although the text says "The permit lasts 4 hours": no word of the label matches.
    The model names the question and copies the answering sentence; code accepts it only
    if the sentence is really in a chunk and the question did not drift off the topic."""
    def norm(t: str) -> str:
        return " ".join(t.lower().split())

    try:
        got = harness.ask_json(
            _Quote,
            "Documents:\n" + "\n\n".join(c.text[:2500] for c in chunks) + f"\n\nTopic: {topic}\n\n"
            'Return JSON. "question": the question a user would most likely ask about this exact '
            'topic. "sentence": the one sentence copied word for word from the documents that '
            "answers that question, or an empty string if no sentence answers it.",
            stage="groundability_quote", temperature=0.0)
    except StructuredGenError:
        return None
    stems = [t[:4] for t in _topic_terms(topic)]  # ponytail: prefix stemming, swap in a stemmer if topics stop being English
    in_question = sum(st in got.question.lower() for st in stems)
    if not stems or in_question < 0.6 * len(stems) or not any(st in got.sentence.lower() for st in stems):
        return None
    quote = norm(got.sentence).rstrip(".")
    cid = next((c.id for c in chunks if len(quote) > 15 and quote in norm(c.text)), None)
    return (cid, got.sentence) if cid else None


def _probe_topic(harness: Harness, index: HybridIndex, topic: str,
                 can_compute: bool = False) -> TopicCoverage:
    qvec = _embed_query(harness, index, topic)
    hits = index.query(topic, vector=qvec, top_k=5)
    # full chunk text — truncating the probe context once hid the very evidence
    # being judged (sick-leave section sat past char 1000 of its chunk)
    retrieved_text = "\n\n---\n\n".join(
        f"[{cid}]\n{index.get_chunk(cid).text[:2500]}" for cid, _ in hits if index.get_chunk(cid)
    )
    prompt, sha = harness.prompts.render(
        "03_groundability_topics", topic=topic, chunks=retrieved_text or "(no chunks retrieved)")
    verdict = _ask_verdict(harness, prompt, "groundability", sha)

    notes: list[str] = []
    corroborated_id: str | None = None
    heading_match = False
    # model said "no evidence" but code found the topic terms verbatim in a
    # retrieved chunk -> one pointed re-ask with the evidence quoted
    if not verdict.evidence_found:
        cid, snippet, heading_match = _corroborate(topic, hits, index)
        if cid and snippet:
            corroborated_id = cid
            notes.append(
                f"deterministic corroboration: '{topic}' terms found verbatim in {cid}; "
                "model verdict disputed, re-asked with evidence quoted")
            re_prompt = (
                f"You previously judged that no chunk addresses the topic, but chunk {cid} "
                f"contains this passage:\n\n\"{snippet}\"\n\n"
                f"Topic: {topic}\n"
                "Reconsider strictly: does this passage (and the chunks below) contain facts "
                "that answer real questions about the topic? Answer with the same JSON schema."
                "\n\n" + (retrieved_text or "")
            )
            verdict = _ask_verdict(harness, re_prompt, "groundability_reask", sha)
            if verdict.evidence_found and cid not in verdict.matched_chunk_ids:
                verdict.matched_chunk_ids.append(cid)

    valid_ids = [cid for cid in verdict.matched_chunk_ids if index.get_chunk(cid) is not None]
    if verdict.evidence_found and not valid_ids:
        # model asserted evidence with no verified chunk IDs -> downgraded automatically
        verdict.evidence_found = False

    # DETERMINISTIC OVERRIDE: the model disputed its own evidence twice, but a
    # retrieved chunk contains the topic's head terms verbatim AND (ideally) a
    # section heading on the topic. Code disposes over a doubled-down opinion.
    # The override is flagged in the artifact — the report shows it, never hides it.
    computed = can_compute and bool(_COMPUTED.search(topic.lower()))
    if not verdict.evidence_found and corroborated_id and (heading_match or computed):
        verdict.evidence_found = True
        if corroborated_id not in valid_ids:
            valid_ids.append(corroborated_id)
        notes.append(
            f"DETERMINISTIC OVERRIDE: model refused twice; {'inputs for the calculator' if computed and not heading_match else 'section heading + head terms'} "
            f"for '{topic}' verified in {corroborated_id}. Marked supported against the "
            "model's judgment — disagreement logged for the report.")

    if not verdict.evidence_found:
        found = _quoted_evidence(harness, topic, [c for cid, _ in hits if (c := index.get_chunk(cid))])
        if found:
            verdict.evidence_found, verdict.reasoning = True, ""
            valid_ids = [found[0]]
            notes = [f'supported by a sentence copied from {found[0]}: "{found[1][:160]}"']

    density = len(valid_ids) / max(1, len(hits)) if hits else 0.0
    # support gates on VERIFIED evidence, never on retrieval fractions —
    # tiny corpora must not be punished for having few chunks
    if verdict.evidence_found and valid_ids:
        status = "supported"
    elif verdict.evidence_found or valid_ids:
        status = "thin"
    else:
        status = "unsupported"
    if verdict.reasoning:
        notes.append(verdict.reasoning[:200])
    return TopicCoverage(
        topic=topic, status=status, evidence_density=round(density, 3),
        supporting_chunk_ids=valid_ids, note=" | ".join(notes) or None,
    )


def run_groundability(harness: Harness, index: HybridIndex, req: RequirementsDoc,
                      attached_tools: list[str] | None = None) -> RequirementsDoc:
    """Probe every must-answer topic; rewrite unsupported ones into must-refuse.

    Tools extend groundability: a live-data topic with no document evidence by
    design stays must-answer when its supplying tool is attached."""
    attached = attached_tools or []
    rows: list[TopicCoverage] = []
    rewriting: list[TopicCoverage] = []
    for topic in req.must_answer_topics:
        tool = _tool_backed(topic, attached)
        if tool and not _probe_topic_would_pass(harness, index, topic):
            rows.append(TopicCoverage(
                topic=topic, status="supported", evidence_density=0.0,
                supporting_chunk_ids=[], note=f"supported via attached tool '{tool}' (live data)"))
            continue
        row = _probe_topic(harness, index, topic, can_compute="calculator" in attached)
        rows.append(row)
        if row.status == "unsupported":
            rewriting.append(row)
            req.must_refuse_topics.append(f"{topic} (uncovered by the documents)")
    # drop rewritten topics from must-answer
    rewrite_names = {r.topic for r in rewriting}
    req.must_answer_topics = [t for t in req.must_answer_topics if t not in rewrite_names]
    req.groundability = GroundabilityMap(rows=rows, rewritten_to_refusal=rewriting)
    return req


def _probe_topic_would_pass(harness: Harness, index: HybridIndex, topic: str) -> bool:
    """Cheap pre-check: deterministic corroboration already passes?"""
    hits = index.query(topic, top_k=5)
    cid, _snippet, heading = _corroborate(topic, hits, index)
    return bool(cid and heading)
