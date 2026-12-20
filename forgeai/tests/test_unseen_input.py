"""What an unseen brief and folder can throw at the factory. No model needed."""
from __future__ import annotations

import builtins
import json
from pathlib import Path

import pytest
import typer

from forge import cli
from forge.core import Chunk, ChunkKind, Provenance
from forge.evals import compiler
from forge.generate.generator import ToolDecision, _hinted_tools, _tool_selection
from forge.ingest import chunk_document
from forge.intake import interviewer
from forge.intake.groundability import _probe_topic, _tool_backed
from forge.judge.judge import _deterministic_fact_match, _numbers_in, _numeric_ok
from forge.llm import Harness, OllamaBackend, StructuredGenError
from forge.retrieve import HybridIndex
from forge.runner.engine import ContractAnswer, run_tool_loop
from forge.spec import AgentDefinition, RequirementsDoc, ToolBinding
from forge.tools import REGISTRY

ROOT = Path(__file__).resolve().parents[1]


def test_interactive_interview_prints_decision_and_takes_default(monkeypatch, capsys):
    class H(Harness):
        def ask_json(self, schema, prompt, **kw):
            return interviewer.QuestionSet(questions=[interviewer.ProposedQuestion(
                question="Include contractors?", decision_resolves="scope_boundary", suggested_default="No")])
    monkeypatch.setattr(builtins, "input", lambda *_: "")
    got, _ = interviewer.run_interview(H(), "brief", "inventory", auto=False)
    assert "[scope_boundary]" in capsys.readouterr().out
    assert got[0].assumed_answer == "No"


@pytest.mark.parametrize("brief", [
    "A marine spares procurement assistant: part numbers, suppliers and lead times.",
    "Answers the crew handbook exactly. Refuse anything about weather, fees or today's news.",
    "Explains our sales forecast process.",
])
def test_loose_words_and_refused_topics_do_not_attach_tools(brief):
    assert _hinted_tools(brief, data_files=[]) == {}


def test_weather_tool_is_vetoed_when_the_brief_has_no_weather_need():
    class H(Harness):
        def ask_json(self, schema, prompt, **kw):
            return schema(selected=[{"name": "open_meteo", "justification": "j", "invoked_when": "w"}], rejected=[])
    d: ToolDecision = _tool_selection(H(), RequirementsDoc(brief_verbatim="HR policy help.", agent_name="a"), "", [])
    assert d.selected == []
    assert any("VETOED" in r["reason"] for r in d.rejected if r["name"] == "open_meteo")


def test_only_live_data_tools_bypass_the_evidence_probe():
    every = list(REGISTRY)
    assert _tool_backed("Relocation fees", every) is None
    assert _tool_backed("Vessel maintenance history", every) is None
    assert _tool_backed("Current weather", every) == "open_meteo"


def test_thousands_separators_and_dates():
    assert _numbers_in("USD 18,500 or 1,234,567.50") == [18500.0, 1234567.5]
    assert _numbers_in("1,5 m, -3 C, 2026-12-17") == [1.5, -3.0, 2026.0, 12.0, 17.0]
    assert _numeric_ok("USD 18,500", 18500.0)
    assert _deterministic_fact_match("minimum 4500 USD", "The minimum is USD 4,500")


def test_messy_tables_load_and_lookup(tmp_path):
    latin, semi = tmp_path / "latin.csv", tmp_path / "semi.csv"
    latin.write_bytes("Part,Maker\nP-1,Café\n".encode("cp1252"))
    semi.write_text("Part;Price\nP-2;10\n", encoding="utf-8")
    look = REGISTRY["csv_lookup"].run
    assert "Café" in look({"file": str(latin), "column": "part", "value": "p-1"})
    assert "Price=10" in look({"file": str(semi), "column": "Part", "value": "P-2"})
    assert "columns: Part, Price" in look({"file": str(semi), "column": "sku", "value": "x"})


def test_long_page_is_split_and_demo_chunks_are_unchanged(tmp_path):
    page = tmp_path / "page.txt"
    page.write_text("Staff get leave. " * 400 + "x" * 2000, encoding="utf-8")
    chunks, _ = chunk_document(page, "d01", 900, 150)
    assert max(len(c.text) for c in chunks) <= 900 + 150 + 2
    for demo in ("hr", "library", "portops"):
        files = sorted((ROOT / "demos" / demo / "docs").iterdir())
        now = [c.text for i, f in enumerate(files, 1) for c in chunk_document(f, f"d{i:02d}")[0]]
        lines = (ROOT / "demos" / demo / "run" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        assert now == [json.loads(line)["text"] for line in lines if line.strip()]


def test_unreadable_files_are_quarantined_by_name(tmp_path):
    (tmp_path / "ok.md").write_text("Leave is 24 days.", encoding="utf-8")
    (tmp_path / "broken.pdf").write_bytes(b"nope")
    (tmp_path / "deck.pptx").write_bytes(b"x")
    (tmp_path / "blank.md").write_text("", encoding="utf-8")
    chunks, metas, bad = cli._ingest_folder(tmp_path, 900, 150)
    assert [m.filename for m in metas] == ["ok.md"] and chunks[0].id == "d01#c000"
    assert {Path(q.source_path).name for q in bad} == {"broken.pdf", "deck.pptx", "blank.md"}


def test_empty_folder_stops_and_rebuild_drops_the_old_evalset(tmp_path, monkeypatch):
    monkeypatch.setattr(OllamaBackend, "problem", lambda self: None)
    docs, out, brief = tmp_path / "docs", tmp_path / "out", tmp_path / "b.md"
    docs.mkdir()
    out.mkdir()
    brief.write_text("b", encoding="utf-8")
    (out / "evalset.jsonl").write_text("stale", encoding="utf-8")
    with pytest.raises(typer.Exit):
        cli.build(brief=brief, docs=docs, out=out, auto=True, requirements=None, chunk_size=900, overlap=150)
    assert not (out / "evalset.jsonl").exists()


def test_bad_tool_args_and_bad_drafts_do_not_end_the_run(tmp_path):
    class H(Harness):
        def ask_text(self, prompt, **kw):
            return 'TOOL: {"tool": "csv_lookup", "args": {"file": "a.csv", "limit": "abc"}}'

        def ask_json(self, schema, prompt, **kw):
            raise StructuredGenError("bad", "", [])

        def yes_no(self, *a, **kw):
            return True
    (tmp_path / "a.csv").write_text("x\n1\n", encoding="utf-8")
    tool = ToolBinding(name="csv_lookup", justification="", invoked_when="",
                       config={"files": [str(tmp_path / "a.csv")]})
    defn = AgentDefinition(name="a", system_prompt="", requirements_digest="", tools=[tool])
    _, calls = run_tool_loop(H(), defn, "q", "ctx")
    assert calls and calls[0]["ok"] is False

    idx = HybridIndex(tmp_path / "i.sqlite")
    idx.add_chunks([Chunk(id="d01#c000", text="Leave is 24 days.", kind=ChunkKind.PARAGRAPH,
                          provenance=Provenance(doc_id="d01", source_path="a", loader="md"))])
    req = RequirementsDoc(brief_verbatim="b", agent_name="a")
    assert compiler.compile_evalset(H(), idx, req) == []
    idx.close()


def test_index_accepts_any_embedding_width_and_survives_reopen(tmp_path):
    chunk = Chunk(id="d01#c000", text="Leave is 24 days.", kind=ChunkKind.PARAGRAPH,
                  provenance=Provenance(doc_id="d01", source_path="a", loader="md"))
    idx = HybridIndex(tmp_path / "w.sqlite")
    idx.add_chunks([chunk], [[0.1] * 384])
    idx.close()
    again = HybridIndex(tmp_path / "w.sqlite")
    assert again.query("zzz", vector=[0.1] * 384) == [("d01#c000", pytest.approx(1 / 61))]
    again.close()


def test_citations_are_normalised_to_bare_ids():
    got = ContractAnswer(citations=["[d03#c000]", "d03#c000", "[d01#c001 | a.pdf], d01#c002", "junk"])
    assert got.citations == ["d03#c000", "d01#c001", "d01#c002", "junk"]


def test_commonest_prompt_defect_picks_the_patch():
    from forge.critic.patches import patch_contract, patch_grounding, select_prompt_defect_patch
    from forge.evaltypes import CaseResult
    cite = CaseResult(case_id="a", refused=False, answer="", cited_valid=False)
    parse = CaseResult(case_id="b", refused=False, answer="", cited_valid=False, parse_failed=True)
    defn = AgentDefinition(name="a", system_prompt="", requirements_digest="")
    assert select_prompt_defect_patch(defn, [parse, cite, cite]) is patch_grounding
    assert select_prompt_defect_patch(defn, [parse]) is patch_contract


def test_computed_topic_needs_calculator_and_document_evidence(tmp_path):
    class Doubter(Harness):
        def ask_json(self, schema, prompt, **kw):
            return schema(evidence_found=False)
    idx = HybridIndex(tmp_path / "g.sqlite")
    idx.add_chunks([Chunk(id="d01#c000", text="Freight charge is USD 45 per order, whatever it costs.",
                          kind=ChunkKind.PARAGRAPH,
                          provenance=Provenance(doc_id="d01", source_path="x\\terms.md", loader="md"))])
    h = Doubter(OllamaBackend(host="http://127.0.0.1:9"))
    assert _probe_topic(h, idx, "Order freight cost with handling surcharge", can_compute=True).status == "supported"
    assert _probe_topic(h, idx, "Order freight cost with handling surcharge").status == "unsupported"
    assert _probe_topic(h, idx, "Freight order information").status == "supported"
    assert _probe_topic(h, idx, "Salary information").status == "unsupported"
    assert _probe_topic(h, idx, "Salary cost", can_compute=True).status == "unsupported"
    assert idx.get_chunk("d01#c000").shown().startswith("(from terms.md)\n")
    idx.close()


def test_refusal_text_is_written_by_code(tmp_path):
    from forge.runner import ForgeAgent

    class Joker(Harness):
        def ask_json(self, schema, prompt, **kw):
            return schema(answer="Refused. Anyway, here is the joke...", refused=True, citations=["d01#c000"])
    idx = HybridIndex(tmp_path / "r.sqlite")
    resp = ForgeAgent(Joker(), idx, AgentDefinition(name="a", system_prompt="", requirements_digest="")).answer("joke?")
    assert resp.refused and "joke" not in resp.answer and resp.citations == []
    assert "don't have grounded information about that" in resp.answer
    idx.close()


def test_guard_second_chance_needs_a_real_quote_on_topic():
    from forge.core import Chunk, Provenance
    from forge.intake.groundability import _quoted_evidence

    class Fixed(Harness):
        def __init__(self, question, sentence):
            self.reply = {"question": question, "sentence": sentence}

        def ask_json(self, schema, prompt, **kw):
            return schema(**self.reply)
    chunks = [Chunk(id="d01#c000", text="Hot work needs a permit. The permit lasts\n4 hours.",
                    kind="paragraph", provenance=Provenance(doc_id="d01", source_path="a", loader="md"))]
    topic = "Duration of hot work permits"
    ask = "How long does a hot work permit last?"
    assert _quoted_evidence(Fixed(ask, "The permit lasts 4 hours."), topic, chunks)[0] == "d01#c000"
    assert _quoted_evidence(Fixed(ask, "The permit lasts 6 hours."), topic, chunks) is None  # invented
    assert _quoted_evidence(Fixed(ask, ""), topic, chunks) is None
    assert _quoted_evidence(Fixed(ask, "The permit lasts 4 hours."), "Dress code", chunks) is None  # drifted
