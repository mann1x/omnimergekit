#!/bin/bash
cd /mnt/sdc/ml/llama.cpp-b12386
taskset -c 16-31 /srv/ml/envs/envs/omnimergekit/bin/python convert_hf_to_gguf.py /mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B --outtype bf16 --outfile /mnt/sdc/ml/cybertiel/gguf/Cyber-Tiel-Coder-27B-A3B-BF16.gguf
rc=$?; [ $rc -eq 0 ] && [ -s /mnt/sdc/ml/cybertiel/gguf/Cyber-Tiel-Coder-27B-A3B-BF16.gguf ] && echo "CONVERT_DONE $(stat -c %s /mnt/sdc/ml/cybertiel/gguf/Cyber-Tiel-Coder-27B-A3B-BF16.gguf)" || echo "CONVERT_FAIL rc=$rc"
