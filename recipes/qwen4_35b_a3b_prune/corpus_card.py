#!/usr/bin/env python3
"""Corpus card (Markdown) of the Qwen4 on-policy corpus built by runhost/corpus_build.sh.

Reads ``card.json`` (replay parts, omk_qad.ids_corpus), ``seqs.p2_<split>.jsonl.stats.json`` and ``p2/p2_runs.json``
(agentic runs), ``suspects.jsonl`` files and, when given, the image scores. Every number in the card comes from
those files; nothing is typed in.

  python3 corpus_card.py --corpus DIR [--vision eval.json --vision-train train.json] [--note FILE] -o card.md
"""
import argparse
import json
import sys
from pathlib import Path

GEN = ("gen_thinking", "gen_answer", "gen_tool")


def pct(a: float, b: float) -> str:
    """a/b as a percentage."""
    return f"{100 * a / b:.0f}%" if b else "-"


def k(n: float) -> str:
    """A token count in thousands or millions."""
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.1f}k" if n >= 1e3 else str(int(n))


def replay_row(name: str, c: dict) -> str:
    """One table row of a replay part or category."""
    g = c.get("gen_tokens", 0)
    return (f"| {name} | {c.get('rows', 0)} | {c.get('answered', 0)} | {c.get('missing', 0) + c.get('error', 0)} | "
            f"{k(c.get('prompt_tokens', 0))} | {k(g)} | " + " | ".join(pct(c.get(x, 0), g) for x in GEN)
            + f" | {c.get('empty_thinking', 0)} | {c.get('capped', 0)} | {c.get('no_end_token', 0)} | "
              f"{c.get('suspects', 0)} |")


HEAD = ("| {} | Rows | Answered | Missing or error | Prompt tokens | Generated | Thinking | Answer | Tool | "
        "Empty thinking | Capped | No end token | Loop suspects |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def main(argv=None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--vision")
    ap.add_argument("--vision-train")
    ap.add_argument("--note", help="a Markdown file appended as 'Notes' (provenance, known weak points)")
    ap.add_argument("--title", default="Qwen4-35B-A3B on-policy corpus",
                    help="card heading: name the model that generated the corpus")
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args(argv)
    d = Path(a.corpus)
    card = json.loads((d / "card.json").read_text())
    parts = card["parts"]
    out = [f"# {a.title}", "", f"Built from `{d}`.", "", "## Replay parts (exact token ids)", "",
           HEAD.format("Part")]
    tot_gen = 0
    for name, p in parts.items():
        out.append(replay_row(name, p["total"]))
        tot_gen += p["total"].get("gen_tokens", 0) if name.endswith("_train") else 0
    for name, p in parts.items():
        if len(p["by_category"]) > 1:
            out += ["", f"### {name} by category", "", HEAD.format("Category")]
            out += [replay_row(c, v) for c, v in p["by_category"].items()]
    p2_gen = 0
    for sp in ("train", "eval"):
        f = d / f"seqs.p2_{sp}.jsonl.stats.json"
        if not f.is_file():
            continue
        t = json.loads(f.read_text())["total"]
        g = t.get("gen_tokens", 0)
        p2_gen += g if sp == "train" else 0
        uns = {x.split(":", 1)[1]: v for x, v in t.items() if x.startswith("unscored:")}
        out += ["", f"## Agentic runs, {sp} (re-rendered, checked against the server's token counts)", "",
                "| Runs | Sequences | Requests | Turns kept | Capped turns kept | Not kept | Tokens | Generated | "
                "Thinking | Answer | Tool | Empty thinking | Tool-call turns | Loop suspects |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
                f"| {t.get('runs', 0)} | {t.get('sequences', 0)} | {t.get('requests', 0)} | {t.get('turns_scored', 0)} "
                f"| {t.get('turns_capped_kept', 0)} | {sum(uns.values())} | {k(t.get('tokens', 0))} | {k(g)} | "
                + " | ".join(pct(t.get(x, 0), g) for x in GEN)
                + f" | {t.get('empty_thinking', 0)} | {t.get('tool_call_turns', 0)} | {t.get('suspects', 0)} |",
                "", "Turns not kept, by reason: " + (", ".join(f"{x} {v}" for x, v in sorted(uns.items())) or "none")
                + "."]
    f = d / "p2" / "p2_runs.json"
    if f.is_file():
        r = json.loads(f.read_text())
        ppt = sorted(r["pass_per_task"].values())
        out += ["", f"Runs of arm `{r['arm']}`: {r['finished']} finished, verdicts {r['verdicts']}; "
                f"{r['tasks_with_pass']} tasks with a PASS (per task: min {ppt[0]}, median {ppt[len(ppt) // 2]}, "
                f"max {ppt[-1]}); held out ({r['eval_rule']}, seed {r['seed']}): "
                + (", ".join(f"`{x}` ({t})" for x, t in r["held_out"].items()) or "none") + "."]
    if tot_gen + p2_gen:
        out += ["", "## Where the generated tokens of the train split come from", "",
                "| Source | Generated tokens | Share |", "|---|---|---|",
                f"| Agentic runs (P2) | {k(p2_gen)} | {pct(p2_gen, tot_gen + p2_gen)} |"]
        out += [f"| {n} | {k(p['total'].get('gen_tokens', 0))} | {pct(p['total'].get('gen_tokens', 0), tot_gen + p2_gen)} |"
                for n, p in parts.items() if n.endswith("_train")]
    sus = [json.loads(x) for f in [d / "suspects.jsonl", *d.glob("seqs.p2_*.jsonl.suspects.jsonl")] if f.is_file()
           for x in f.read_text().splitlines() if x.strip()]
    out += ["", f"## Loop suspects ({len(sus)})", ""]
    out += [f"- {s.get('part')} `{s.get('id') or s.get('run')}` {s.get('category')}: {s.get('where', '')} "
            f"repeat20 {s.get('repeat20')} repeat50 {s.get('repeat50')} tool {s.get('tool_repeat50', '-')}, "
            f"{s.get('gen_tokens')} generated tokens" for s in sus] or ["None."]
    for title, path in (("held-out images", a.vision), ("train images", a.vision_train)):
        if path:
            v = json.loads(Path(path).read_text())
            out += ["", f"## Vision check, {title} (reference found in the answer)", "",
                    "| Kind | Answered | Reference found |", "|---|---|---|"]
            out += [f"| {kind} | {x['answered']}/{x['rows']} | "
                    + (f"{x['found']}/{x['answered']}" if x["scored"] else "not scored") + " |"
                    for kind, x in v["kinds"].items()]
    if a.note:
        out += ["", "## Notes", "", Path(a.note).read_text().strip()]
    Path(a.output).write_text("\n".join(out) + "\n")
    print("CARD_WRITTEN", a.output, len(out), "lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
