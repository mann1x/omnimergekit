#!/bin/bash
export CUDA_VISIBLE_DEVICES=1
export GGUF=/mnt/sdc/ml/cybertiel/gguf/Cyber-Tiel-Coder-27B-A3B-Q8_0.gguf LLAMA=/mnt/sdc/ml/llama.cpp-b12386 REPO=/srv/ml/repos/omnimergekit PY=/srv/ml/envs/envs/omnimergekit/bin/python OUTD=/mnt/sdc/ml/cybertiel/eval_template_ab
taskset -c 0-15 bash $REPO/recipes/cyber_tiel_coder_35b_a3b_prune/eval/template_ab.sh
