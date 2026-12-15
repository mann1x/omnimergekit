#!/bin/bash
# bm-919: build the RELEASE checkpoint of the 27B prune from the chosen drop map (owner 2026-12-16: Uw4_ml20_ws).
# Unlike cand_build.sh this is the canonical re-sharded build (no symlinks), carries every non-weight file of the stock
# repo, and is verified WHOLE: every tensor of the output is compared with stock (unchanged tensors bit-equal, sliced
# tensors bit-equal to the kept expert rows), not three sample layers.
#   release_build.sh MAP_NAME [OUT_NAME]      -> $Q/release/OUT_NAME (default Qwen4-27B-A3B-Coder)     lines REL_*
set -u; n=${1:?drop map name}; out=${2:-Qwen4-27B-A3B-Coder}; Q=/mnt/sdc/ml/qwen4; D=$Q/dropmap_v1; M=/mnt/sdc/ml/models/Qwen4-35B-A3B
R=$Q/release/$out; PY=/srv/ml/envs/envs/omk-qwen4/bin/python; ED=$Q/repo/recipes/qwen3_6_35b_a3b_prune/expert_drop_qwen35b.py
L=$Q/release/$out.build.log; ts() { date -u +%FT%TZ; }; say() { echo "[$(ts)] $*" | tee -a "$L"; }; mkdir -p $Q/release
[ -e $R/BUILD_DONE ] && { say "REL_SKIP $out already built"; exit 0; }
[ -s $D/$n.json ] || { say "REL_FAIL no drop map $D/$n.json"; exit 1; }
free=$(df --output=avail -BG /mnt/sdc | tail -1 | tr -dc 0-9); [ "$free" -ge "${MIN_FREE_G:-140}" ] || { say "REL_ABORT only ${free}G free on /mnt/sdc (the checkpoint is ~97G)"; exit 1; }
say "REL_START $out from $n map sha256 $(sha256sum $D/$n.json | cut -c1-64) recipe $(cut -c1-40 $Q/repo/recipes/qwen4_35b_a3b_prune/runhost/COMMIT 2>/dev/null)"
nice taskset -c 24-31 $PY $ED --source-dir $M --drop-map $D/$n.json --output-dir $R > $Q/release/$out.expert_drop.log 2>&1 || { say "REL_FAIL expert_drop $(tail -1 $Q/release/$out.expert_drop.log | cut -c1-200)"; exit 1; }
# every non-weight file of the stock repo that the tool did not write (tokenizer / encoding / processor code, licence ...)
for f in "$M"/*; do b=$(basename "$f"); case "$b" in model-*.safetensors|model.safetensors.index.json|config.json|README.md|*.omk.json|download.log|MANIFEST.tsv) continue;; esac
  [ -e "$R/$b" ] || cp -r "$f" "$R/" || { say "REL_FAIL copy $b"; exit 1; }; done
cp $D/$n.json $R/drop_map.json
nice taskset -c 24-31 $PY -I - $M $R $D/$n.json <<'PY' 2>&1 | tee -a "$L" | tail -3
import json, re, sys, torch
from safetensors import safe_open
src, dst, dm = sys.argv[1:4]; drop = json.load(open(dm))
wa = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]; wb = json.load(open(f"{dst}/model.safetensors.index.json"))["weight_map"]
assert set(wb) <= set(wa), sorted(set(wb) - set(wa))[:5]
missing = sorted(set(wa) - set(wb)); fa, fb = {}, {}
def get(d, wm, cache, k):
    sh = wm[k]
    if sh not in cache:
        cache.clear(); cache[sh] = safe_open(f"{d}/{sh}", "pt")
    return cache[sh].get_tensor(k)
same = sliced = 0; fam = {}
for k in sorted(wb, key=lambda k: (wa[k], k)):
    a, b = get(src, wa, fa, k), get(dst, wb, fb, k)
    if a.shape == b.shape:
        assert torch.equal(a, b), f"{k}: differs from stock"; same += 1; continue
    m = re.search(r"layers\.(\d+)\.", k); key = m.group(1) if m and not k.startswith("mtp") else "mtp"
    keep = [i for i in range(a.shape[0]) if i not in set(drop[key])]
    assert len(keep) == 192 and b.shape == (192, *a.shape[1:]), (k, tuple(a.shape), tuple(b.shape), key)
    assert torch.equal(a[keep], b), f"{k}: kept expert rows differ from stock"; sliced += 1
    f = re.sub(r"\.\d+\.", ".N.", k); fam[f] = fam.get(f, 0) + 1
cfg = json.load(open(f"{dst}/config.json")); assert cfg["text_config"]["num_experts"] == 192
print("REL_VERIFY ok:", same, "tensors bit-equal to stock,", sliced, "sliced tensors bit-equal to the 192 kept expert rows,", len(missing), "stock tensors absent", missing[:3])
print("REL_VERIFY sliced families:", json.dumps(fam))
PY
grep -q "REL_VERIFY ok" "$L" || { say "REL_FAIL verification"; exit 1; }
( cd $R && sha256sum model-*.safetensors model.safetensors.index.json config.json drop_map.json > SHA256SUMS )
touch $R/BUILD_DONE; say "REL_DONE $out $(du -sh $R | cut -f1) $(ls $R/model-*.safetensors | wc -l) shards $(tail -1 $Q/release/$out.expert_drop.log | cut -c1-110)"
