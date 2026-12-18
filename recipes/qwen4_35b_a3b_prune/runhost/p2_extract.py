#!/usr/bin/env python3
"""P2 (agentic runs) -> capture trees + the train / held-out run lists.

Takes every finished run of the arm, extracts the ``model_requests`` archive of each PASS run once into
``<out>/runs/run-<id>/`` (the archives are never modified), and splits the PASS runs: held out = K runs per difficulty
class (default HARD=1,MEDIUM=2,EASY=3; classes from the shared task-difficulty file), each from a task that keeps at
least one other PASS run in train, seed 0 -- the rule of the Cyber-Tiel corpus (ct_corpus_split.py). Non-PASS runs
are counted by verdict and never used.

  python3 p2_extract.py --arm ARM --difficulty FILE --out DIR [--eval HARD=1,MEDIUM=2,EASY=3] [--seed 0]

Writes ``runs.train.tsv`` / ``runs.eval.tsv`` (run<TAB>task<TAB>class) and ``p2_runs.json``.
"""
import argparse
import collections
import glob
import io
import json
import os
import random
import re
import subprocess
import tarfile

BIN, REPO = "/mnt/sdc/automaticum/bin/automaticum", "/mnt/sdc/automaticum/repo"
ENV = {"AUTOMATICUM_CONFIG": "/mnt/sdc/automaticum/config", "PATH": "/usr/bin:/bin"}
BLOBS = "/mnt/sdc/automaticum/data/blobs"


def amc(*args: str) -> str:
    """Output of one automaticum command."""
    return subprocess.run([BIN, *args], capture_output=True, text=True, env=ENV, cwd=REPO, check=True).stdout


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--difficulty", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval", default="HARD=1,MEDIUM=2,EASY=3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--since", default="", help="only runs started at or after this UTC time (ISO), e.g. a regen of "
                    "the same arm (bm-926 Razor corpus)")
    a = ap.parse_args()
    cls = {}
    for ln in open(a.difficulty):
        f = ln.split()
        if len(f) >= 5 and f[0] in ("EASY", "MEDIUM", "HARD"):
            cls[f[4]] = f[0]
    runs = json.loads(amc("run", "ls", "-arm-name", a.arm, "-state", "finished", "-limit", "10000", "-json"))
    if len(runs) >= 10000:
        raise SystemExit("P2X_ABORT the run listing is at its limit of 10000: runs would be missed")
    if a.since:
        runs = [r for r in runs if str(r.get("started_at") or "") >= a.since]
    verdicts = collections.Counter(r.get("verdict") or "none" for r in runs)
    ok = sorted((r for r in runs if r.get("verdict") == "PASS"), key=lambda r: r["id"])
    dst = os.path.join(a.out, "runs")
    os.makedirs(dst, exist_ok=True)
    missing = []
    for r in ok:
        rid = r["id"]
        if os.path.isdir(f"{dst}/run-{rid}"):
            continue
        m = re.search(r"model_requests\s+requests\s+\S+\s+\S+\s+([0-9a-f]{12})", amc("run", "show", rid))
        blob = glob.glob(f"{BLOBS}/{m.group(1)[:2]}/{m.group(1)[2:4]}/{m.group(1)}*") if m else []
        if not blob:
            missing.append(rid)
            continue
        raw = subprocess.run(["zstd", "-dc", blob[0]], capture_output=True, check=True).stdout
        tarfile.open(fileobj=io.BytesIO(raw)).extractall(dst + ".tmp", filter="data")
        os.rename(f"{dst}.tmp/run-{rid}", f"{dst}/run-{rid}")
    have = [r for r in ok if r["id"] not in missing]
    by_task = collections.defaultdict(list)
    for r in have:
        by_task[r["task"]].append(r["id"])
    rng, held = random.Random(a.seed), {}
    for spec in a.eval.split(","):
        c, k = spec.split("=")
        cands = sorted(t for t, v in by_task.items() if cls.get(t) == c and len(v) >= 2)
        for t in rng.sample(cands, min(int(k), len(cands))):
            held[sorted(by_task[t])[0]] = t
    for name, keep in (("train", lambda r: r["id"] not in held), ("eval", lambda r: r["id"] in held)):
        with open(os.path.join(a.out, f"runs.{name}.tsv"), "w") as w:
            for r in have:
                if keep(r):
                    w.write(f"{r['id']}\t{r['task']}\t{cls.get(r['task'], 'UNCLASSED')}\n")
    info = {"arm": a.arm, "finished": len(runs), "verdicts": dict(verdicts), "pass": len(ok), "no_archive": missing,
            "tasks_with_pass": len(by_task), "pass_per_task": {t: len(v) for t, v in sorted(by_task.items())},
            "held_out": held, "eval_rule": a.eval, "seed": a.seed,
            "unclassed_tasks": sorted(t for t in by_task if t not in cls),
            "wall_min_pass": round(sum(r.get("wall_ms", 0) for r in ok) / 60000, 1)}
    json.dump(info, open(os.path.join(a.out, "p2_runs.json"), "w"), indent=1)
    print("P2X_DONE", {k: info[k] for k in ("finished", "verdicts", "pass", "tasks_with_pass", "held_out")},
          "no_archive", len(missing), "unclassed", info["unclassed_tasks"])
    return 0 if not missing else 2


if __name__ == "__main__":
    raise SystemExit(main())
