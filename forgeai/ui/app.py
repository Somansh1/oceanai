"""ForgeAI web UI: build an agent, talk to it, inspect its evidence.

Run with:
    streamlit run ui/app.py
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from html import escape
from pathlib import Path
from types import SimpleNamespace

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forge.ingest import SUPPORTED
from forge.llm import Harness, OllamaBackend
from forge.retrieve import HybridIndex
from forge.runner import ForgeAgent
from forge.spec import AgentDefinition, RequirementsDoc

SCRATCH = ROOT / "runs" / "scratch"  # gitignored, so demo builds never reach a commit
PRESETS = {"My own": None, "HR policy": "hr", "Port operations": "portops", "Library": "library"}
KINDS = {
    "answerable": "Lookup", "cross_doc": "Across documents", "ambiguous": "Vague question",
    "numeric": "Arithmetic", "refusal": "Out of scope", "canary": "Trap",
    "rephrase_a": "Reworded pair", "rephrase_b": "Reworded pair",
}
FAILURES = {
    "retrieval_miss": "Right passage not found", "prompt_defect": "Incomplete or badly formed",
    "hallucination": "Not supported by the source", "wrong_refusal": "Refused a valid question",
    "judge_unstable": "Judge disagreed with itself", "unexplained": "Unexplained",
}
ACTIVITY = {
    "ingesting documents": "Reading documents", "embedding chunks": "Indexing documents",
    "interviewing the brief": "Looking for gaps in the brief",
    "synthesizing requirements": "Listing topics to answer and refuse",
    "selecting tools": "Choosing tools", "probing groundability": "Checking topics against the documents",
    "generating prompt candidates": "Drafting prompts",
    "compiling eval set from documents": "Writing questions, traps and reworded pairs",
    "assembling definition": "Writing the agent", "optimizing": "Testing the prompts",
}


# ------------------------------------------------------------------ reading runs
def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def read_lines(path: Path) -> list[dict]:
    try:
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    except (OSError, json.JSONDecodeError):
        return []


def agents() -> dict[str, str]:
    """Run folder -> label. Tested local builds (newest first), the demos, then untested builds."""
    local = [p.parent for base in (ROOT / "runs", SCRATCH) for p in base.glob("*/definition.json")]
    local.sort(key=lambda p: ((p / "scorecard.json").exists(),
                              (p / "definition.json").stat().st_mtime), reverse=True)
    tested = [p for p in local if (p / "scorecard.json").exists()]
    demos = sorted(p.parent for p in (ROOT / "demos").glob("*/run/definition.json"))
    return {str(p): f"{(read_json(p / 'definition.json') or {}).get('name', 'Agent')}  ·  "
                    f"{p.relative_to(ROOT).as_posix()}" for p in tested + demos + local[len(tested):]}


def pick_agent() -> Path | None:
    options = agents()
    if not options:
        st.info("No agents yet. Build one first.")
        return None
    if st.session_state.get("agent") not in options:
        st.session_state["agent"] = next(iter(options))
    return Path(st.selectbox("Agent", list(options), format_func=options.get, key="agent"))


def tags(items, tone: str = "") -> str:
    return "".join(f"<span class='tag {tone}'>{escape(str(i))}</span>" for i in items)


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


@st.cache_data(ttl=5, show_spinner=False)
def model_problem() -> str | None:
    return OllamaBackend().problem()


def model_ready() -> bool:
    problem = model_problem()
    if problem:
        st.error(f"The local model isn't ready. {problem}")
    return not problem


# ------------------------------------------------------------------ background build
@st.cache_resource
def job_slot() -> dict:
    """One build at a time (one GPU). It lives in the server, so changing page or
    reloading the browser does not stop it."""
    return {"job": None}


def start_job(run_dir: Path, commands: list[list[str]], docs: str,
              tuning: list[str], draft: bool = False) -> None:
    job = SimpleNamespace(dir=run_dir, docs=docs, tuning=tuning, draft=draft, start=time.time(), end=None,
                          code=None, proc=None, stopped=False, log=run_dir / "ui_build.log")

    def work() -> None:
        code = 1
        try:
            with job.log.open("w", encoding="utf-8") as log:
                for args in commands:
                    if job.stopped:
                        break
                    job.proc = subprocess.Popen(
                        [sys.executable, "-m", "forge.cli", *args], cwd=ROOT, stdout=log,
                        stderr=subprocess.STDOUT,
                        env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
                             "FORCE_COLOR": "1"})  # makes rich print its progress lines
                    code = job.proc.wait()
                    if code:
                        break
        finally:
            job.code, job.end = code, time.time()

    job_slot()["job"] = job
    threading.Thread(target=work, daemon=True).start()


def job_log(job) -> str:
    raw = job.log.read_text(encoding="utf-8", errors="replace") if job.log.exists() else ""
    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", raw)


def activity(job) -> str:
    """The factory's latest spinner line, in plain words."""
    seen = re.findall(r"[\u2800-\u28ff] ([^\u2800-\u28ff\r\n]+)", job_log(job)[-2000:])
    line = seen[-1].strip() if seen else ""
    return ACTIVITY.get(line.rstrip("…"), line.capitalize())


def stop_job(job) -> None:
    job.stopped = True
    if job.proc and job.proc.poll() is None:
        job.proc.terminate()


def progress_html(job) -> str:
    """Stages are read from the files the factory writes, so this shows what really happened."""
    d = job.dir

    def fresh(name: str) -> bool:
        p = d / name
        return p.exists() and p.stat().st_mtime >= job.start - 1

    stages = [("Read documents, check topics, write the agent", "definition.json")]
    if not job.draft:
        stages += [("Write the tests", "evalset.jsonl"), ("Test and improve", "results.jsonl"),
                   ("Write the report", "report.md")]
    details: dict[str, str] = {}
    if fresh("definition.json"):
        req = read_json(d / "requirements.json") or {}
        tools = [t["name"] for t in (read_json(d / "definition.json") or {}).get("tools", [])]
        bad = len(read_json(d / "quarantine.json") or [])
        details["definition.json"] = (
            f"Read {(files := len(read_json(d / 'docmeta.json') or []))} file{'s' * (files != 1)}"
            + (f", couldn't read {bad}" if bad else "")
            + f". Tools: {escape(', '.join(tools)) or 'none needed'}.<br>"
            + tags(req.get("must_answer_topics", []), "ok")
            + tags([f"Refuses: {t}" for t in req.get("must_refuse_topics", [])], "bad"))
    if fresh("evalset.jsonl"):
        details["evalset.jsonl"] = f"Wrote {len(read_lines(d / 'evalset.jsonl'))} tests from the documents."
    if fresh("results.jsonl") and (sc := read_json(d / "scorecard.json")):
        details["results.jsonl"] = f"{sc['passed']} of {sc['total']} tests passed."

    rows, reached = [], True
    for n, (label, name) in enumerate(stages, 1):
        if fresh(name):
            state, mark = "done", "✓"
        elif reached:
            state, mark = ("now", str(n)) if job.end is None else ("failed", "!")
            if state == "now":
                details[name] = escape(activity(job))
            reached = False
        else:
            state, mark = "wait", str(n)
        rows.append(f"<li class='{state}'><span class='dot'>{mark}</span><div><b>{label}</b>"
                    f"<div class='small muted'>{details.get(name, '')}</div></div></li>")
    return f"<div class='card'><ol class='steps'>{''.join(rows)}</ol></div>"


@st.fragment(run_every=2)
def live_progress() -> None:
    job = job_slot()["job"]
    if job is None or job.end is not None:
        st.rerun()  # leave the polling loop and draw the finished page
    st.html(progress_html(job))
    left, right = st.columns([4, 1], vertical_alignment="center")
    left.caption(f"{clock(time.time() - job.start)} elapsed. "
                 "You can open other pages while this runs.")
    if right.button("Stop build", width="stretch"):
        stop_job(job)


# ------------------------------------------------------------------ build page
def apply_preset() -> None:
    demo = PRESETS.get(st.session_state["preset"] or "My own")
    home = ROOT / "demos" / str(demo)
    st.session_state["brief"] = (home / "brief.md").read_text(encoding="utf-8").strip() if demo else ""
    st.session_state["docs"] = str(home / "docs") if demo else ""


def build_args(out: Path, docs: str) -> list[str]:
    return ["--brief", str(out / "brief.md"), "--docs", docs, "--out", str(out)]


def tuning_args() -> list[str]:
    s = st.session_state
    return (["--max-iterations", str(s["rounds"])]
            + ([] if s["tournament"] else ["--skip-tournament"])
            + (["--max-tokens", str(s["token_cap"])] if s["token_cap"] else []))


def show_files(docs: str) -> bool:
    """List what is in the folder. True when there is something to build from."""
    if not docs:
        return False
    if not Path(docs).is_dir():
        st.error("That folder doesn't exist. Check the path.")
        return False
    files = sorted(p for p in Path(docs).rglob("*")
                   if p.is_file() and not p.name.startswith((".", "~$")))
    good = [p.name for p in files if p.suffix.lower() in SUPPORTED]
    bad = [f"Can't read {p.name}" for p in files if p.suffix.lower() not in SUPPORTED]
    st.html(tags(good[:12]) + (tags([f"and {len(good) - 12} more"]) if len(good) > 12 else "")
            + tags(bad[:6], "bad") + (tags([f"and {len(bad) - 6} more"], "bad") if len(bad) > 6 else ""))
    if not good:
        st.error(f"No readable files here. Supported types: {', '.join(sorted(SUPPORTED))}.")
    return bool(good)


def page_build() -> None:
    st.title("Build an agent")
    st.html("<p class='lead'>Describe the assistant you need and point to its documents. "
            "ForgeAI writes it, tests it against those documents, and reports what still fails.</p>")
    job = job_slot()["job"]
    if job:
        if job.end is None:
            live_progress()
        else:
            finished_build(job)
        return

    ready = model_ready()
    st.segmented_control("Start from", list(PRESETS), key="preset", on_change=apply_preset)
    st.text_area("Brief", key="brief", height=150,
                 placeholder="Who is it for, what should it answer, and what must it refuse?")
    st.text_input("Document folder", key="docs", placeholder=r"C:\path\to\documents")
    brief = st.session_state["brief"].strip()
    docs = st.session_state["docs"].strip().strip('"')  # Explorer's "Copy as path" adds quotes
    has_files = show_files(docs)

    with st.expander("Options"):
        a, b = st.columns(2, gap="large")
        a.toggle("Let me review the topics first", key="review",
                 help="Pauses once the topics are drafted, so you can edit them.")
        a.toggle("Try three prompts and keep the best", key="tournament")
        a.text_input("Save as", key="run_name")
        b.slider("Improvement rounds", 1, 3, key="rounds", help="Each round repeats every test.")
        b.number_input("Token limit (0 for none)", 0, 2_000_000, step=10_000, key="token_cap")

    if st.button("Build agent", type="primary", disabled=not (brief and has_files and ready)):
        name = re.sub(r"[^\w-]+", "_", st.session_state["run_name"]).strip("_") or "studio_run"
        out = SCRATCH / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.md").write_text(brief, encoding="utf-8")
        review = st.session_state["review"]
        command = ["build" if review else "run", *build_args(out, docs), "--auto"]
        tuning = tuning_args()
        start_job(out, [command + ([] if review else tuning)], docs, tuning, draft=review)
        st.rerun()


def finished_build(job) -> None:
    ok = job.code == 0 and not job.stopped
    if ok and job.draft:
        review_form(job)
        return
    if ok:
        st.subheader(f"{(read_json(job.dir / 'definition.json') or {}).get('name', 'Your agent')} is ready")
        if sc := read_json(job.dir / "scorecard.json"):
            st.html(f"<div class='card'>{score_html('Score', sc)}</div>")
    else:
        st.subheader("Build stopped" if job.stopped else "The build didn't finish")
        if not job.stopped:
            log = re.sub(r"[\u2800-\u28ff] [^\u2800-\u28ff\r\n]+[\r\n]*", "", job_log(job))
            st.code(log.strip()[-1500:] or "The factory printed no message.", language=None)
    with st.container(horizontal=True, vertical_alignment="center"):
        if ok:
            chat, results = st.button("Chat with it", type="primary"), st.button("See results")
            if chat or results:
                st.session_state["agent"] = str(job.dir)
                st.switch_page(CHAT if chat else RESULTS)
        if st.button("Build another" if ok else "Back to the brief",
                     type="secondary" if ok else "primary"):
            job_slot()["job"] = None
            st.rerun()
        st.caption(f"Took {clock(job.end - job.start)}")
    st.html(progress_html(job))


def review_form(job) -> None:
    req = RequirementsDoc.model_validate_json(
        (job.dir / "requirements.json").read_text(encoding="utf-8"))
    st.subheader("Review the topics")
    st.caption("Testing starts when you approve. Put one topic on each line.")
    if req.groundability and (gaps := [r.topic for r in req.groundability.rewritten_to_refusal]):
        st.warning("You asked for these, but the documents don't cover them: " + "; ".join(gaps))
    with st.form("review_form"):
        a, b = st.columns(2)
        audience = a.text_input("Audience", req.audience or "")
        tone = b.text_input("Tone", req.tone or "")
        answer = a.text_area("Will answer", "\n".join(req.must_answer_topics), height=190)
        refuse = b.text_area("Will refuse", "\n".join(req.must_refuse_topics), height=190)
        approved = st.form_submit_button("Approve and continue", type="primary")
    if st.button("Discard draft"):
        job_slot()["job"] = None
        st.rerun()
    if approved:
        req.audience, req.tone = audience.strip() or req.audience, tone.strip() or req.tone
        req.must_answer_topics = [x.strip() for x in answer.splitlines() if x.strip()]
        req.must_refuse_topics = [x.strip() for x in refuse.splitlines() if x.strip()]
        path, out = job.dir / "approved_requirements.json", str(job.dir)
        path.write_text(req.model_dump_json(indent=2), encoding="utf-8")
        start_job(job.dir, [
            ["build", *build_args(job.dir, job.docs), "--requirements", str(path)],
            ["evaluate", out, "--compile-only"],
            ["optimize", out, *job.tuning],
            ["report", out]], job.docs, job.tuning)
        st.rerun()


# ------------------------------------------------------------------ chat page
def ask(run: Path, defn: AgentDefinition, question: str) -> dict:
    try:
        index = HybridIndex(run / "index.sqlite")
        try:
            r = ForgeAgent(Harness(OllamaBackend()), index, defn, run_dir=run).answer(question)
        finally:
            index.close()  # an open handle blocks a rebuild on Windows
    except Exception as exc:
        return {"role": "assistant", "text": f"That question failed: {exc}. Try again."}
    return {"role": "assistant", "text": r.answer or "(no answer)", "refused": r.refused,
            "citations": r.citations, "tools": r.tool_calls}


def example_questions(run: Path) -> list[str]:
    passed = {r["case_id"] for r in read_lines(run / "results.jsonl") if r["passed"]}
    cases = [c for c in read_lines(run / "evalset.jsonl") if c["id"] in passed]
    return ([c["question"] for c in cases if c["kind"] == "answerable"][:2]
            + [c["question"] for c in cases if c["expected_refusal"]][:1])


def page_chat() -> None:
    st.title("Chat")
    run = pick_agent()
    if run is None:
        return
    defn = AgentDefinition.model_validate_json((run / "definition.json").read_text(encoding="utf-8"))
    chunks = {c["id"]: c["text"] for c in read_lines(run / "chunks.jsonl")}
    names = {m["doc_id"]: m["filename"] for m in read_json(run / "docmeta.json") or []}
    tools = ", ".join(t.name for t in defn.tools) or "none, it answers from the documents alone"
    st.caption(f"Documents: {', '.join(names.values())}. Tools: {tools}.")
    if (job := job_slot()["job"]) and job.end is None:
        st.info("A build is using the model, so answers will be slower.")
    ready = model_ready()
    log = st.session_state.setdefault("chats", {}).setdefault(str(run), [])

    def show(msg: dict) -> None:
        user = msg["role"] == "user"
        with st.chat_message(msg["role"], avatar=f":material/{'person' if user else 'smart_toy'}:"):
            if msg.get("refused"):
                st.html("<span class='tag bad'>Refused</span>")
            st.markdown(msg["text"].replace("$", r"\$"))  # two dollar signs would render as maths
            for cid in msg.get("citations", []):
                with st.expander(f"{names.get(cid.split('#')[0], 'Source')}  ·  {cid}",
                                 icon=":material/description:"):
                    st.text(chunks.get(cid, "This passage isn't in the index."))
            for call in msg.get("tools", []):
                with st.expander(f"Used {call.get('tool')}", icon=":material/build:"):
                    st.json(call.get("args", {}))
                    st.text(str(call.get("result", ""))[:1500])

    for msg in log:
        show(msg)
    question = st.chat_input("Ask a question", disabled=not ready)
    if not log and not question:
        ideas, box = example_questions(run), st.empty()
        with box.container():
            if ideas:
                st.caption("Try one of its test questions")
            for i, idea in enumerate(ideas):
                if st.button(idea, key=f"idea{i}", disabled=not ready):
                    question = idea
        if question:
            box.empty()
    if question:
        log.append({"role": "user", "text": question})
        show(log[-1])
        with st.spinner("Searching the documents"):
            log.append(ask(run, defn, question))
        st.rerun()
    if log and st.button("Clear conversation"):
        log.clear()
        st.rerun()


# ------------------------------------------------------------------ results page
def score_html(label: str, sc: dict, sub: bool = False) -> str:
    c, lo, hi = " sub" * sub, sc["wilson_low"] * 100, sc["wilson_high"] * 100
    return (
        f"<div class='score'><div><div class='small muted'>{escape(label)}</div>"
        f"<div class='num{c}'>{sc['score']:.0%}</div>"
        f"<div class='small muted'>{sc['passed']} of {sc['total']} tests</div></div>"
        f"<div><div class='scale{c}'><i style='left:{lo:.1f}%;width:{hi - lo:.1f}%'></i>"
        f"<u style='left:{sc['score'] * 100:.1f}%'></u></div>"
        f"<div class='ends small muted'><span>0%</span><span>95% interval: {lo:.0f}% to {hi:.0f}%</span>"
        "<span>100%</span></div></div></div>")


def why_failed(case: dict, r: dict) -> list[str]:
    checks = [
        (r.get("parse_failed"), "The answer wasn't in the required format."),
        (case["expected_refusal"] and not r["refused"], "It should have refused."),
        (not case["expected_refusal"] and r["refused"], "It refused, but a test expected an answer."),
        (r.get("cited_valid") is False, "It cited a passage it wasn't given."),
        (r.get("expected_retrieved") is False, "Search didn't find the right passage."),
        (r.get("numeric_ok") is False, f"The number differs from the expected {case.get('expected_value')}."),
        *[(not hit, f"Missing fact: {fact}") for fact, hit in r.get("fact_matches", {}).items()],
        (r.get("grounded") is False, "The judge found no support for it in the cited text."),
    ]
    return [text for failed, text in checks if failed] or ["No single check explains it."]


def tests_html(rows: list[tuple[dict, dict]]) -> str:
    out = []
    for case, r in rows:
        ok = r["passed"]
        if case["expected_refusal"]:
            expected = "A refusal"
        else:
            expected = "; ".join(case["expected_facts"]) or str(case.get("expected_value") or "A supported answer")
        fields = [("Expected", escape(expected)),
                  ("Agent said", escape(r["answer"] or ("Refused" if r["refused"] else "(empty)"))),
                  ("Cited", escape(", ".join(r["citations"]) or "Nothing"))]
        if not ok:
            fields.insert(2, ("Why it failed", "<br>".join(map(escape, why_failed(case, r)))))
        out.append(
            f"<details><summary><span class='tag {'ok' if ok else 'bad'}'>{'Pass' if ok else 'Fail'}</span>"
            f"<span>{escape(case['question'])}</span>"
            f"<span class='small muted'>{KINDS.get(case['kind'], case['kind'])} · {case['id']}</span></summary>"
            "<div class='body'><dl>" + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in fields)
            + "</dl></div></details>")
    return f"<div class='rows'>{''.join(out)}</div>"


def table(head: list[str], rows: list[list[str]]) -> str:
    return ("<div class='card'><table class='plain'><thead><tr>" + "".join(f"<th>{h}</th>" for h in head)
            + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
            + "</tbody></table></div>")


def show_tests(run: Path, sc: dict) -> None:
    results = {r["case_id"]: r for r in read_lines(run / "results.jsonl")}
    pairs = [(c, results[c["id"]]) for c in read_lines(run / "evalset.jsonl") if c["id"] in results]
    failed = [p for p in pairs if not p[1]["passed"]]
    passed = [p for p in pairs if p[1]["passed"]]
    groups = {f"Failed ({len(failed)})": failed, f"Passed ({len(passed)})": passed, f"All ({len(pairs)})": pairs}
    choice = st.segmented_control("Show", list(groups), default=next(iter(groups)),
                                  label_visibility="collapsed", key=f"filter_{run}")
    rows = groups.get(choice, pairs)
    if rows is failed and sc.get("by_failure"):
        st.html(tags([f"{FAILURES.get(k, k)}: {n}" for k, n in sc["by_failure"].items()], "bad"))
    if rows:
        st.html(tests_html(rows))
    else:
        st.caption("No tests in this group.")


def show_improvements(run: Path, sc: dict) -> None:
    entries = (read_json(run / "iterations.json") or {}).get("entries", [])
    rows = []
    for patch in (p for e in entries for p in e["patches"]):
        undone = patch.get("rolled_back")
        rows.append([
            str(patch["iteration"] + 1), escape(FAILURES.get(patch["failure_class"], patch["failure_class"])),
            escape(patch["change"]), f"{patch['score_before']:.0%} to {patch['score_after']:.0%}",
            tags(["Rolled back" if undone else "Kept"], "bad" if undone else "ok")])
    if not rows:
        st.caption("No changes were made.")
        return
    st.html(table(["Round", "Main problem", "Change made", "Score", "Outcome"], rows))
    best = max(e["scorecard"]["passed"] for e in entries)
    if best != sc["passed"]:
        st.caption(f"The best round passed {best} tests; the final score of {sc['passed']} was "
                   "recorded separately. Answers vary slightly between runs.")


def show_scope(run: Path) -> None:
    req, defn = read_json(run / "requirements.json") or {}, read_json(run / "definition.json") or {}
    rows = []
    for r in (req.get("groundability") or {}).get("rows", []):
        missing = r["status"] == "unsupported"
        rows.append([escape(r["topic"]), tags(["Not covered" if missing else "Covered"], "bad" if missing else "ok"),
                     escape(", ".join(r["supporting_chunk_ids"]) or (r.get("note") or "")[:200])])
    if rows:
        st.html(table(["Topic requested", "In the documents?", "Evidence"], rows))
    st.subheader("Will refuse")
    st.html(tags(req.get("must_refuse_topics") or ["Nothing listed"], "bad"))
    st.subheader("Tools")
    st.html(table(["Tool", "Decision", "Reason"], [
        *[[escape(t["name"]), tags(["Attached"], "ok"), escape(t["justification"])] for t in defn.get("tools", [])],
        *[[escape(t["name"]), tags(["Left out"]), escape(t["reason"])] for t in defn.get("rejected_tools", [])]]))


def page_results() -> None:
    st.title("Results")
    run = pick_agent()
    if run is None:
        return
    sc, base = read_json(run / "scorecard.json"), read_json(run / "scorecard_baseline_human.json")
    if not sc:
        st.info("This agent hasn't been tested yet. Its results appear when its build finishes.")
        return
    body = score_html("Built by ForgeAI" if base else "Score", sc)
    if base:
        gap = abs(sc["passed"] - base["passed"])
        overlap = sc["wilson_low"] <= base["wilson_high"] and base["wilson_low"] <= sc["wilson_high"]
        body += (score_html("Written by hand", base, sub=True)
                 + f"<p class='small muted' style='margin:24px 0 0'>They differ by {gap} test{'s' * (gap != 1)}. "
                 + ("The intervals overlap, so this doesn't show that either one is better."
                    if overlap else "The intervals don't overlap.") + "</p>")
    st.html(f"<div class='card'>{body}</div>")

    tests, tuning, scope, full = st.tabs(["Tests", "Improvements", "Topics and tools", "Full report"])
    with tests:
        show_tests(run, sc)
    with tuning:
        show_improvements(run, sc)
    with scope:
        show_scope(run)
    with full:
        if (run / "report.md").exists():
            text = (run / "report.md").read_text(encoding="utf-8")
            st.download_button("Download report", text, file_name="report.md", mime="text/markdown")
            st.markdown(text.replace("$", r"\$"))
        else:
            st.caption("No report yet.")

    if entries := (read_json(run / "ledger.json") or {}).get("entries", []):
        tokens = sum(e.get("in_tokens", 0) + e.get("out_tokens", 0) for e in entries)
        seconds = sum(e.get("latency_ms", 0) for e in entries) / 1000
        st.caption(f"Cost: {len(entries)} model calls, {tokens:,} tokens, {seconds / 60:.0f} minutes of model time.")


# ------------------------------------------------------------------ how it works
def page_how() -> None:
    st.title("How it works")
    st.html("<p class='lead'>The model proposes, code decides. Wherever a small model could go wrong, "
            "code checks what it can and the report shows the rest.</p>")
    st.html(table(["Step", "The model", "Code"], [
        ["<b>1. Interview</b>", "Suggests questions about the brief",
         "Keeps at most five, each tied to a design decision. Unattended runs record the defaults as assumptions"],
        ["<b>2. Check topics</b>", "Judges whether the documents cover each topic",
         "Confirms the evidence exists. Topics without it move to the refuse list"],
        ["<b>3. Write the agent</b>", "Drafts prompts and suggests tools",
         "Rejects tools the brief doesn't need, and saves the agent as data"],
        ["<b>4. Write the tests</b>", "Writes questions, traps and reworded pairs",
         "Drops tests whose expected facts fail a check against their source"],
        ["<b>5. Judge</b>", "Answers yes or no about one fact at a time",
         "Checks citations, numbers and refusals, then calculates the score and its interval"],
        ["<b>6. Improve</b>", "Answers the tests again after each change",
         "Finds the most common failure, applies one patch, and rolls it back if the score drops"],
        ["<b>7. Report</b>", "Not used", "Writes up the score, the remaining failures and the cost"],
    ]))


# ------------------------------------------------------------------ app shell
st.set_page_config(page_title="ForgeAI", page_icon=":material/construction:", layout="wide")
st.html(Path(__file__).with_name("style.css"))
st.logo(Path(__file__).with_name("logo.svg"), size="large")
DEFAULTS = {"preset": "My own", "brief": "", "docs": "", "review": False, "tournament": True,
            "run_name": "studio_run", "rounds": 1, "token_cap": 0, "agent": None}
for key, value in DEFAULTS.items():
    # re-assigning keeps a widget's value while its page is not on screen
    st.session_state[key] = st.session_state.get(key, value)

CHAT = st.Page(page_chat, title="Chat", icon=":material/forum:", url_path="chat")
RESULTS = st.Page(page_results, title="Results", icon=":material/fact_check:", url_path="results")
st.navigation([
    st.Page(page_build, title="Build", icon=":material/construction:", default=True), CHAT, RESULTS,
    st.Page(page_how, title="How it works", icon=":material/schema:", url_path="how"),
], position="top").run()
