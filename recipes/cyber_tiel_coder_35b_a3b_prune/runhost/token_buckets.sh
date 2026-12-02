#!/bin/bash
# Per-token-bucket dropped-routing share (owner 2026-12-02: end-of-turn / multi-turn hypothesis). GPU1, ~5 min.
set -uo pipefail
D=/mnt/sdc/ml/cybertiel; REPO=/srv/ml/repos/omnimergekit; RD=$REPO/recipes/cyber_tiel_coder_35b_a3b_prune
PYT=/srv/ml/envs/envs/omk-modelopt/bin/python; SRC=/mnt/sdc/ml/models/Huihui-Ornith-1.5-35B-A3B-abliterated
O=$D/protect/v2/buckets; mkdir -p $O; export CUDA_VISIBLE_DEVICES=1
taskset -c 0-15 $PYT $RD/token_bucket_drop_share.py --model $SRC --corpus $D/protect/v2/protect_corpus_v2.jsonl \
  --cats code_agree,code_delta --extra-cat cybench_pass:30 --extra-cat cyber_mcq_agree:100 \
  --drop coder=$D/results/drop_map_184e_cybertiel_coder_tc.json --drop neuromancer=$D/neuromancer/drop_map_184e_neuromancer_full.json \
  --out $O/buckets_protect_v2.json
taskset -c 0-15 $PYT $RD/token_bucket_drop_share.py --model $SRC --corpus $D/results/router_calib_corpus_cybertiel_sharp_full.jsonl \
  --cats targeted_mpe,targeted_lcb,humaneval,mbpp,gsm8k,ifeval --max-per-cat 40 \
  --drop coder=$D/results/drop_map_184e_cybertiel_coder_tc.json --drop neuromancer=$D/neuromancer/drop_map_184e_neuromancer_full.json \
  --out $O/buckets_calib.json
