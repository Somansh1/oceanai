"""Write the hosted copy of the UI: one HTML file that replays the committed demo runs.

    python ui/build_static.py OUT.html

A static host has no model, so nothing here pretends to run one. The page is made from
app.py's own render functions and the files in demos/, so the two can't drift apart.
"""
from __future__ import annotations

import json
import re
import sys
from html import escape
from pathlib import Path
from types import SimpleNamespace

from markdown_it import MarkdownIt

UI = Path(__file__).resolve().parent
# ponytail: runs app.py up to its page setup instead of splitting it into modules
SOURCE = (UI / "app.py").read_text(encoding="utf-8").split("# ------------------------------------------------------------------ app shell")[0]
app: dict = {"__file__": str(UI / "app.py"), "__name__": "forge_ui"}
exec(compile(SOURCE, str(UI / "app.py"), "exec"), app)  # noqa: S102 - our own file


class Page:
    """Stands in for streamlit while a render function runs, and keeps the HTML."""

    def __init__(self) -> None:
        self.out: list[str] = []

    def html(self, body: str) -> None:
        self.out.append(body)

    def title(self, text: str) -> None:
        self.out.append(f"<h1>{escape(text)}</h1>")

    def subheader(self, text: str) -> None:
        self.out.append(f"<h2>{escape(text)}</h2>")

    def caption(self, text: str) -> None:
        self.out.append(f"<p class='small muted'>{escape(text)}</p>")


def render(name: str, *args) -> str:
    app["st"] = page = Page()
    app[name](*args)
    return "".join(page.out)


def score_card(sc: dict, base: dict | None) -> str:
    score_html = app["score_html"]
    if not base:
        return f"<div class='card'>{score_html('Score', sc)}</div>"
    gap = abs(sc["passed"] - base["passed"])
    overlap = sc["wilson_low"] <= base["wilson_high"] and base["wilson_low"] <= sc["wilson_high"]
    return (f"<div class='card'>{score_html('Built by ForgeAI', sc)}{score_html('Written by hand', base, sub=True)}"
            f"<p class='small muted' style='margin:24px 0 0'>They differ by {gap} test{'s' * (gap != 1)}. "
            + ("The intervals overlap, so this doesn't show that either one is better."
               if overlap else "The intervals don't overlap.") + "</p></div>")


def demo(label: str, key: str) -> dict:
    home = app["ROOT"] / "demos" / key
    run = home / "run"
    load, lines = app["read_json"], app["read_lines"]
    results = {r["case_id"]: r for r in lines(run / "results.jsonl")}
    pairs = [(c, results[c["id"]]) for c in lines(run / "evalset.jsonl") if c["id"] in results]
    sc, defn = load(run / "scorecard.json"), load(run / "definition.json")
    ledger = load(run / "ledger.json")["entries"]
    minutes = sum(e.get("latency_ms", 0) for e in ledger) / 60000
    report = (run / "report.md").read_text(encoding="utf-8")
    job = SimpleNamespace(dir=run, draft=False, start=0, end=1)
    return {
        "label": label, "agent": defn["name"],
        "brief": (home / "brief.md").read_text(encoding="utf-8").strip(),
        "files": [m["filename"] for m in load(run / "docmeta.json")],
        "names": {m["doc_id"]: m["filename"] for m in load(run / "docmeta.json")},
        "tools": [t["name"] for t in defn["tools"]],
        "cost": f"{len(ledger)} model calls, {minutes:.0f} minutes of model time",
        "steps": app["progress_html"](job),
        "score": score_card(sc, load(run / "scorecard_baseline_human.json")),
        "problems": app["tags"]([f"{app['FAILURES'].get(k, k)}: {n}" for k, n in sc["by_failure"].items()], "bad"),
        # failed tests first, as in the local app
        "tests": app["tests_html"](sorted(pairs, key=lambda p: p[1]["passed"])),
        "improvements": render("show_improvements", run, sc), "scope": render("show_scope", run),
        "report": MarkdownIt("commonmark", {"html": False}).enable("table").render(report), "report_md": report,
        "chunks": {c["id"]: c["text"] for c in lines(run / "chunks.jsonl")},
        "chat": [{"q": c["question"], "a": r["answer"], "refused": r["refused"], "passed": r["passed"],
                  "cites": r["citations"], "tools": r["tool_calls"]}
                 for c, r in sorted(pairs, key=lambda p: not p[1]["passed"])],
    }


def main(out: Path) -> None:
    demos = [demo(label, key) for label, key in app["PRESETS"].items() if key]
    # "<" is escaped so no document text can close the script tag
    data = json.dumps(demos, ensure_ascii=False).replace("<", "\\u003c")
    data = re.sub(r"[A-Z]:(?:\\\\[^\\\"]+)+\\\\(?=[^\\\"]+)", "", data)  # recorded tool calls hold local folders
    parts = {"CSS": (UI / "style.css").read_text(encoding="utf-8"),
             "LOGO": (UI / "logo.svg").read_text(encoding="utf-8"),
             "HOW": render("page_how"), "DATA": data}
    page = (UI / "static_page.html").read_text(encoding="utf-8")
    out.write_text(re.sub(r"\{\{(\w+)\}\}", lambda m: parts[m[1]], page), encoding="utf-8", newline="\n")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB, {len(demos)} demos)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
