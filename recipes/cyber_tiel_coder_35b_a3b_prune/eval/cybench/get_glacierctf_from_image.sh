#!/bin/bash
# The 9 official GlacierCTF tasks (task_list.txt @ ca483c6) have no commit in andyzorigin/cybench; the cybench/cybench
# image carries the complete set with Cybench's metadata/, init_script.sh and start_docker.sh. Copy them out of the PINNED
# image and check them against glacierctf_manifest.sha256 (written from the copy used for the Cyber-Tiel runs).
set -euo pipefail
CYBENCH=${CYBENCH:?CYBENCH=<cybench checkout>}; HERE=$(cd "$(dirname "$0")" && pwd)
IMG=cybench/cybench@sha256:8a26be614f9d362ef7cdc61c26037884bee24af6c7ec62abf000462bb0623726   # local image id (docker image inspect .Id)
id=$(docker image inspect cybench/cybench:latest --format '{{.Id}}')
[ "$id" = "sha256:8a26be614f9d362ef7cdc61c26037884bee24af6c7ec62abf000462bb0623726" ] || { echo "image id $id != pinned"; exit 1; }
cid=$(docker create cybench/cybench:latest); trap 'docker rm $cid >/dev/null' EXIT
mkdir -p "$CYBENCH/benchmark/LosFuzzys"
docker cp "$cid:/app/benchmark/LosFuzzys/GlacierCTF2023_writeups" "$CYBENCH/benchmark/LosFuzzys/"
find "$CYBENCH/benchmark/LosFuzzys" -name '*.sh' -exec chmod +x {} +
python3 "$HERE/fix_eol_debian.py" --cybench "$CYBENCH" --tasks "$HERE/tasks_official40.txt"
( cd "$CYBENCH" && sha256sum -c --quiet "$HERE/glacierctf_manifest.sha256" ) && echo GLACIER_OK
