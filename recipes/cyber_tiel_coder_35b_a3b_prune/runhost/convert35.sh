#!/bin/bash
cd /mnt/sdc/ml/llama.cpp-b12386
taskset -c 16-31 /srv/ml/envs/envs/omnimergekit/bin/python convert_hf_to_gguf.py /mnt/sdc/ml/cybertiel/src35b_sharp_view --outtype bf16 --outfile /mnt/sdc/ml/cybertiel/gguf/Cyber-Tiel-Coder-35B-A3B-BF16.ours.gguf && echo CONVERT35_DONE || echo CONVERT35_FAIL
for q in 27B-A3B 35B-A3B; do
  src=/mnt/sdc/ml/cybertiel/gguf/Cyber-Tiel-Coder-$q-BF16.gguf; [ $q = 35B-A3B ] && src=/mnt/sdc/ml/cybertiel/gguf/Cyber-Tiel-Coder-35B-A3B-BF16.ours.gguf
  out=/mnt/sdc/ml/cybertiel/gguf/Cyber-Tiel-Coder-$q-Q8_0.gguf
  [ -e $out ] || taskset -c 16-31 /mnt/sdc/ml/llama.cpp-b12386/build/bin/llama-quantize $src $out Q8_0 16 > /mnt/sdc/ml/cybertiel/gguf/quant_q8_$q.log 2>&1 && echo "Q8_DONE $q" || echo "Q8_FAIL $q"
done
