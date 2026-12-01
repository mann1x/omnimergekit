#!/bin/bash
cd /mnt/sdc/ml/cybertiel/code
taskset -c 16-31 /srv/ml/envs/envs/omk-modelopt/bin/python expert_drop_qwen35b.py --source-dir /mnt/sdc/ml/models/Huihui-Ornith-1.5-35B-A3B-abliterated --drop-map ../results/drop_map_184e_cybertiel_coder_tc.json --output-dir /mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B
rc=$?; n=$(ls /mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B/*.safetensors 2>/dev/null | wc -l)
[ $rc -eq 0 ] && [ $n -gt 0 ] && echo "BUILD_DONE shards=$n $(du -sb /mnt/sdc/ml/models/Cyber-Tiel-Coder-27B-A3B | cut -f1)" || echo "BUILD_FAIL rc=$rc"
