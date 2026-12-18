#!/usr/bin/env python3
"""P2 queue planner (bm-909 Cyber-Tiel, reused for bm-919 Qwen4 with KEY_PREFIX) (reads `automaticum run ls -json` on stdin). Prints a JSON plan:
{"pass": n, "real": n, "active": n, "queue": [[task, key, lane], ...], "done": bool}
Real attempt = finished with verdict PASS/FAIL/TIMEOUT (SKIPPED/ABORTED/INVALID are not attempts -> re-queued).
Phase A: every pool task without a PASS gets one run (<= MAX_ATTEMPTS real attempts). Phase B (fill): once no task is in
phase A, one more run on the tasks with the fewest PASS (>= 1), until TARGET_PASS. Queue depth capped at DEPTH."""
import json, os, sys, collections
pool = [l.strip() for l in open(sys.argv[1]) if l.strip()]
target, max_att, depth = int(os.environ.get("TARGET_PASS", 155)), int(os.environ.get("MAX_ATTEMPTS", 4)), int(os.environ.get("DEPTH", 16))
max_to = int(os.environ.get("MAX_TIMEOUTS", 2))
PFX = os.environ.get("KEY_PREFIX", "bm919-p2")   # idempotency-key prefix (bm-909 used bm909-p2)
d = json.load(sys.stdin); runs = d if isinstance(d, list) else d.get("runs", d)
SINCE = os.environ.get("P2_SINCE", "")   # a regen of the same arm (bm-926 Razor): finished runs before it do not count
if SINCE:
    runs = [r for r in runs if r.get("state") in ("queued", "running", "held") or str(r.get("started_at") or "") >= SINCE]
P, R, A, N, TO = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
lanes = os.environ.get("LANES", "lane-1 lane-2 lane-3 lane-4 lane-5 lane-6 lane-7 lane-8").split()
LL = collections.Counter({l: 0 for l in lanes})   # our queued+running runs per lane: run start pins the lane at queue time
for r in runs:
    t = r["task"]; N[t] += 1
    if r.get("state") in ("queued", "running", "held"):   # held = endpoint or lane paused: still active, never re-queued
        A[t] += 1
        if r.get("lane") in LL: LL[r["lane"]] += 1
    elif r.get("verdict") in ("PASS", "FAIL", "TIMEOUT"):
        R[t] += 1; P[t] += r["verdict"] == "PASS"; TO[t] += r["verdict"] == "TIMEOUT"
tot_pass, active = sum(P.values()), sum(A.values())
q = []; room = max(0, depth - active)
def lane():
    l = min(lanes, key=lambda x: (LL[x], x)); LL[l] += 1; return l
phaseA = [t for t in pool if P[t] == 0 and R[t] < max_att and TO[t] < max_to]
if tot_pass < target:
    for t in phaseA:
        if room and A[t] == 0: q.append([t, f"{PFX}-{t.replace('/', '-')}-n{N[t]+1}", lane()]); room -= 1; N[t] += 1
    if not any(A[t] == 0 for t in phaseA):   # fill once every phase-A task is queued/running (was: phaseA empty -> lanes idled on the last in-flight phase-A runs, 12-04)
        cands = sorted((t for t in pool if P[t] >= 1), key=lambda t: (P[t] + A[t], t))
        need = target - tot_pass - active
        for t in cands:
            if room <= 0 or need <= 0: break
            if A[t]: continue
            q.append([t, f"{PFX}-{t.replace('/', '-')}-n{N[t]+1}", lane()]); room -= 1; need -= 1; N[t] += 1
done = active == 0 and not q and (tot_pass >= target or (not phaseA and not any(P[t] for t in pool)))
print(json.dumps({"pass": tot_pass, "real": sum(R.values()), "active": active, "tasks_with_pass": sum(1 for t in pool if P[t]),
                  "phaseA_left": len(phaseA), "timeout_dropped": sorted(t for t in pool if P[t] == 0 and TO[t] >= max_to), "queue": q, "done": done}))
