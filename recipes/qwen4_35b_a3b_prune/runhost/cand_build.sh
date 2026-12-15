#!/bin/bash
# bm-919: build the pruned HF checkpoint of one candidate drop map (CPU + disk): --link-unchanged symlinks the 10 stock
# shards without expert / router tensors (36 GiB) and rewrites the other 23 (55 GiB instead of 85); slice routers + experts
# (+ the MTP head, drop_map["mtp"]) with expert_drop_qwen35b.py, copy the tokenizer / encoding / processor files that
# tool does not know for Qwen4, and check that the router rows of the kept experts equal the stock rows.
#   cand_build.sh NAME        drop map $Q/dropmap_v1/NAME.json -> $Q/cand/NAME        lines CAND_BUILD_*
set -u; n=${1:?candidate}; Q=/mnt/sdc/ml/qwen4; C=$Q/cand; D=$Q/dropmap_v1; M=/mnt/sdc/ml/models/Qwen4-35B-A3B
PY=/srv/ml/envs/envs/omk-qwen4/bin/python; ED=$Q/repo/recipes/qwen3_6_35b_a3b_prune/expert_drop_qwen35b.py
ts() { date -u +%FT%TZ; }; mkdir -p $C
# one build per candidate at a time: a pre-build started by canary_chain.sh and the build in front of the server
# start may meet; the second waits on the lock and then finds BUILD_DONE
exec 9> $C/$n.lock; flock 9
[ -e $C/$n/BUILD_DONE ] && [ -e $C/$n/tiktoken.model ] && { echo "[$(ts)] CAND_BUILD_SKIP $n"; exit 0; }
if [ ! -e $C/$n/BUILD_DONE ]; then
  # space: PREWARM=1 (pre-build of the NEXT candidate) gives up when a third checkpoint would not leave 200G free;
  # the build in front of a server start waits for the previous candidate's shards to be removed instead
  need=${MIN_FREE_G:-120}; [ "${PREWARM:-0}" = 1 ] && need=200
  for i in $(seq 1 180); do free=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9); [ "$free" -ge "$need" ] && break
    [ "${PREWARM:-0}" = 1 ] && { echo "[$(ts)] CAND_BUILD_PREWARM_SKIP $n: ${free}G free"; exit 0; }; sleep 10; done
  [ "$free" -ge "$need" ] || { echo "[$(ts)] CAND_BUILD_ABORT $n: only ${free}G free on /mnt/sdc after 30 min"; exit 1; }
  echo "[$(ts)] CAND_BUILD_START $n map sha $(sha256sum $D/$n.json | cut -c1-16)"
  nice taskset -c 24-31 $PY $ED --source-dir $M --drop-map $D/$n.json --output-dir $C/$n --link-unchanged > $C/$n.build.log 2>&1 || { echo "[$(ts)] CAND_BUILD_FAIL $n $(tail -1 $C/$n.build.log | cut -c1-200)"; exit 1; }
fi
for f in configuration.json encoding_qwen4.py processing_qwen4.py qwen4_detector.py tiktoken.model tokenization_qwen4.py LICENSE; do cp -n $M/$f $C/$n/ || exit 1; done
[ -d $C/$n/tokenizer-compat ] || cp -r $M/tokenizer-compat $C/$n/ || exit 1
nice taskset -c 24-31 $PY -I - $M $C/$n $D/$n.json <<'PY' || { echo "[$(ts)] CAND_BUILD_FAIL $n identity gate"; exit 1; }
import json, sys, torch
from safetensors import safe_open
src, dst, dm = sys.argv[1:4]; drop = json.load(open(dm))
def get(d, name):
    wm = json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"]
    with safe_open(f"{d}/{wm[name]}", "pt") as f: return f.get_tensor(name)
for li in (0, 17, 39):
    for t, ax in (("gate.weight", 0), ("experts.down_proj", 0)):
        name = f"model.language_model.layers.{li}.mlp.{t}"
        a, b = get(src, name), get(dst, name); keep = [i for i in range(a.shape[0]) if i not in set(drop[str(li)])]
        assert b.shape[0] == len(keep) == 192, (name, b.shape, len(keep))
        assert torch.equal(a[keep], b), f"{name}: kept rows differ from stock"
print("identity gate ok: layers 0/17/39 router + down_proj rows of the 192 kept experts are bit-equal to stock")
PY
touch $C/$n/BUILD_DONE
echo "[$(ts)] CAND_BUILD_END $n $(du -sh $C/$n | cut -f1) $(tail -1 $C/$n.build.log | cut -c1-120)"
