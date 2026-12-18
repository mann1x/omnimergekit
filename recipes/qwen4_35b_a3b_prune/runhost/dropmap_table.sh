#!/bin/bash
# bm-919: one table for every candidate drop map whose held-out scoring finished: NLL increase over the stock model
# (nats per generated token) per group. Rows = candidates, sorted by the agentic column. CPU only, seconds.
#   dropmap_table.sh [OUT_DIR]      writes OUT_DIR/eval/nll_table.json + .txt
#   EVALDIR=DIR dropmap_table.sh    the same table for any dir of <name>/shard_0 maps (e.g. the n-gram arms of bm-926)
#   STOCK=DIR                       the reference map (default the stock 35B map_v1_eval_all; e.g. an unpatched arm)
set -u
Q=/mnt/sdc/ml/qwen4; D=${1:-$Q/dropmap_v1}; HERE=$(dirname "$(readlink -f "$0")"); PY=/mnt/sdc/envs/vllm-qwen4/bin/python; E=${EVALDIR:-$D/eval}
C=(); for d in $(ls -d "$E"/*/shard_0 2>/dev/null); do n=$(basename "$(dirname "$d")"); grep -a -q "^QMAP_DONE" "$d/run.log" 2>/dev/null && C+=(--cand "$n=$d"); done
[ ${#C[@]} -gt 0 ] || { echo "no finished candidate"; exit 1; }
set -f
G=(--group "agentic=^p2_" --group "code=^p3(py)?_" --group "tools=^p1_[a-z]+\\|(agentic|hermes|opencode|kimi31b|swe)\$"
   --group "multiling=^p1_[a-z]+\\|multilingual\$" --group "chat_v2=^p1_[a-z]+\\|ifchat_v2\$" --group "chat_v1=^p1_[a-z]+\\|ifchat_v1\$"
   --group "math=^p1_[a-z]+\\|math\$" --group "science=^p1_[a-z]+\\|science\$" --group "photo=\\|img_photo\$"
   --group "image=^pimg_" --group "all=.")
nice taskset -c 24-31 "$PY" -I "$HERE/../dropmap_nll.py" --stock "${STOCK:-$Q/map_v1_eval_all}" "${C[@]}" "${G[@]}" --json "$E/nll_table.json" > /dev/null || exit 1
python3 - "$E/nll_table.json" <<'PY' | tee "$E/nll_table.txt"
import json, sys
d = json.load(open(sys.argv[1])); gs = list(d); cands = [k for k in d[gs[0]] if k not in ("tokens", "stock")]
print(f"{'':18s}" + "".join(f"{g:>10s}" for g in gs))
print(f"{'tokens':18s}" + "".join(f"{d[g]['tokens']:>10d}" for g in gs))
print(f"{'stock NLL':18s}" + "".join(f"{d[g]['stock']['nll']:>10.4f}" for g in gs))
for c in sorted(cands, key=lambda c: d[gs[0]][c]["nll_increase"]):
    print(f"{c:18s}" + "".join(f"{d[g][c]['nll_increase']:>+10.4f}" for g in gs))
PY
