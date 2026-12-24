"""Build lcb_v6_mix_100: ALL 77 hard problems of lcb_v6_77q + the 23 most recent MEDIUM problems of the same
LiveCodeBench release_v6 window (functional, contest_date >= 2024-01-01), disjoint from the 77.

Owner 2026-12-24 (bm-926, Qwen4-27B ternary evals): "lcb 100q should be a mix of hard, all, plus some medium".
Hard 77 first (same order as lcb_v6_77q_taskids.json), then the 23 medium sorted by contest_date descending
(ties by task_id) so the medium tail is the least contaminated part of the pool. Deterministic given the
release_v6 snapshot.

Usage: python eval/lcb/build_lcb_v6_mix_100.py   -> eval/lcb/lcb_v6_mix_100_taskids.json
"""
import json
import sys
from pathlib import Path

L = Path(__file__).resolve().parent
sys.path.insert(0, str(L))
import lcb_helpers  # noqa: E402

HARD = json.load(open(L / "lcb_v6_77q_taskids.json"))
N_MED = 100 - len(HARD)
MIN_DATE = "2024-01-01"  # the lcb_v6_77q window

med = lcb_helpers.load_lcb(100000, difficulty="medium", min_date=MIN_DATE, testtype="functional")
pool = [r for r in med if r["task_id"] not in set(HARD)]
pool.sort(key=lambda r: (str(r.get("contest_date", "")), r["task_id"]), reverse=True)
picked = [r["task_id"] for r in pool[:N_MED]]
assert len(picked) == N_MED, f"only {len(picked)} medium available"
assert not set(picked) & set(HARD)
ids = HARD + picked
print(f"hard {len(HARD)} + medium {len(picked)} = {len(ids)}; medium pool {len(pool)}; "
      f"medium dates {pool[N_MED - 1].get('contest_date')} .. {pool[0].get('contest_date')}")
(L / "lcb_v6_mix_100_taskids.json").write_text(json.dumps(ids, indent=1) + "\n")
print("wrote", L / "lcb_v6_mix_100_taskids.json")
