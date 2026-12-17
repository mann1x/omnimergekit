#!/bin/bash
# bm-932 (owner 2026-12-17 "Ok to razor experiment"): RAZOR's scores (arXiv 2609.30465: consensus residual, leave-one-out,
# router refill) as the statistic inside our category targeting. Only the statistic changes: the categories, their
# weights (Uw4_ml20: agentic + code + multilingual 2.0, ifchat_v2 + images 1.5, ...), rank per category, weighted max,
# floor 32 and 64 dropped per layer stay as in dropmap_candidates6.sh. Plan: backup_models docs/plans/plan_bm932_*.md.
#   razor.sh map GPU SHARD/N           sample pass of the UNPRUNED model with the RAZOR sums (map.sh, $M/shard_<i>);
#                                      shards 0/10 and 1/10 are two disjoint 10 % samples over every part
#   razor.sh merge NAME I [I ...]      sum shards I.. into $M/NAME (e.g. merge s01 0 1)
#   razor.sh candidates SRC TAG        SRC = $M/shard_0 | $M/s01 ...: one drop map per statistic -> $D/Rz<TAG>_<stat>.json
#                                      (wsum = the control: Uw4's own statistic on the same sample)
#   razor.sh eval GPU NAME [NAME ...]  masked held-out NLL of candidates (dropmap_eval.sh with D=$D)
#   razor.sh table                     NLL increase over stock per group for every evaluated candidate (dropmap_table.sh)
#   razor.sh overlap                   dropped (layer, expert) pairs shared between the candidates and with Uw4_ml20_ws
# STATS / PRIOR override the statistics and the --rms-prior of the _rms ones (0 = RAZOR's plain conditional RMS).
set -u; set -f
Q=/mnt/sdc/ml/qwen4; M=${M:-$Q/razor_v1}; D=${D:-$Q/dropmap_razor}; HERE=$(dirname "$(readlink -f "$0")"); R=$HERE/..
PY=/mnt/sdc/envs/vllm-qwen4/bin/python; MDM=$Q/repo/recipes/qwen3_6_35b_a3b_prune/make_drop_map.py
DROP=${DROP:-64}; GEN=thinking+answer+tool+end; PRIOR=${PRIOR:-0}
STATS=${STATS:-wsum rcs_rms rcs_tot loo_rms refill_rms refill_tot reap_rms}
mkdir -p "$D"; L=$D/razor.log; say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
case ${1:-} in
map)    MAP=$M RAZOR=1 bash "$HERE/map.sh" start "${2:?gpu}" "${3:?shard i/n}" ;;
merge)  n=${2:?name}; shift 2; dirs=(); for i in "$@"; do dirs+=("$M/shard_$i"); done
        "$PY" -I "$R/qwen4_expert_map.py" --merge "${dirs[@]}" --out "$M/$n" 2>&1 | tee -a "$L" ;;
candidates)
  src=${2:?map dir}; tag=${3:?tag}; [ -s "$src/map.json" ] || { say "RZ_FAIL no finished map in $src"; exit 1; }
  # the categories of dropmap_candidates2.sh (competence_cats.json) and the weights of Uw4_ml20_ws (dropmap_candidates6.sh)
  G=(--group "agentic_gen=^p2_train\\|@$GEN" --group "agentic_ctx=^p2_train\\|@ctx" --group "other_ctx=^(p1|p3|p3py|pimg)_train\\|@ctx")
  W=(--cat-weight agentic_gen=2.0 --cat-weight agentic_ctx=2.0 --cat-weight p1_multilingual=2.0 --cat-weight p1_ifchat_v2=1.5
     --cat-weight p1_ifchat_v1=0.5 --cat-weight p1_science=0.0 --cat-weight p1_math=0.5 --cat-weight p1_cp=0.5)
  for c in agentic hermes opencode kimi31b swe ifchat_v1 ifchat_v2 multilingual math science cp; do G+=(--group "p1_$c=^p1_train\\|$c\$@$GEN"); done
  for c in cpp csharp go java rust typescript python; do G+=(--group "code_$c=\\|code_$c\$@$GEN"); W+=(--cat-weight "code_$c=2.0"); done
  for c in chart document photo scene_text ui webpage; do G+=(--group "img_$c=\\|img_$c\$@image+thinking+answer+end"); W+=(--cat-weight "img_$c=1.5"); done
  say "RZ_CAND_START src $src tag $tag stats $STATS prior $PRIOR recipe $(cut -c1-40 "$HERE/../../../COMMIT" 2>/dev/null)"
  for st in $STATS; do
    P=(); case $st in *_rms|*_mean) P=(--rms-prior "$PRIOR");; esac
    nice taskset -c 24-31 "$PY" -I "$R/qwen4_map_export.py" --map "$src" "${G[@]}" --stat "$st" "${P[@]}" \
      -o "$D/competence_${tag}_$st.json" > "$D/export_${tag}_$st.log" 2>&1 || { say "RZ_FAIL export $st: $(tail -n 1 "$D/export_${tag}_$st.log" | cut -c1-200)"; continue; }
    python3 "$MDM" --competence-map "$D/competence_${tag}_$st.json" --drop-count "$DROP" --score tc --agg wmax --floor-count 32 \
      --mtp-strategy global "${W[@]}" -o "$D/Rz${tag}_$st.json" 2>&1 | tail -1 | cut -c1-200 | tee -a "$L"
    [ -s "$D/Rz${tag}_$st.json" ] && say "RZ_CAND Rz${tag}_$st" || say "RZ_FAIL make_drop_map $st"
  done
  say "RZ_CAND_DONE $tag" ;;
eval)   shift; D=$D bash "$HERE/dropmap_eval.sh" "$@" ;;
table)  bash "$HERE/dropmap_table.sh" "$D" ;;
overlap)
  python3 - "$D" "$Q/dropmap_v1/Uw4_ml20_ws.json" <<'PY' | tee "$D/overlap.txt"
import glob, json, os, sys
d, ref = sys.argv[1], sys.argv[2]
def pairs(f):
    m = json.load(open(f))
    return {(l, int(e)) for l, es in m.items() if l.isdigit() for e in es}
maps = {"Uw4_full": pairs(ref), **{os.path.basename(f)[:-5]: pairs(f) for f in sorted(glob.glob(d + "/Rz*.json")) if "provenance" not in f}}
names = list(maps)
print("dropped pairs shared (of %d each)" % len(maps["Uw4_full"]))
print(" " * 22 + "".join("%9s" % n[-8:] for n in names))
for a in names:
    print("%-22s" % a + "".join("%9.3f" % (len(maps[a] & maps[b]) / len(maps[a])) for b in names))
PY
  ;;
*) sed -n 2,16p "$0"; exit 2 ;;
esac
