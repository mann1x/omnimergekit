#!/bin/bash
set -o pipefail
eval "$(grep -m1 '^export HF_TOKEN=' ~/.bashrc)"; export HF_TOKEN="${HF_TOKEN:?HF_TOKEN must be exported}"
/srv/ml/envs/envs/omk-modelopt/bin/python - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated",
    revision="7269f0953054d68b3cacbd9ad729921258732007",
    local_dir="/mnt/sdc/ml/models/Huihui-Ornith-1.5-35B-A3B-abliterated", max_workers=8)
print("DL_PATH", p)
PY
rc=$?
cd /mnt/sdc/ml/models/Huihui-Ornith-1.5-35B-A3B-abliterated && n=$(ls model-*.safetensors 2>/dev/null | wc -l)
[ $rc -eq 0 ] && [ "$n" = 16 ] && echo "GET_BF16_DONE shards=$n $(du -sb . | cut -f1)" || echo "GET_BF16_FAIL rc=$rc shards=$n"
