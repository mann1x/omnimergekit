#!/bin/bash
# Push the Qwen4-27B-A3B-Coder GGUF tiers (HF ManniX-ITA/Qwen4-27B-A3B-Coder-GGUF) to ollama.com mannix/qwen4-27b-a3b-coder
# from bs2's xollama (127.0.0.1:22434; >= 0.40.21, the version library/qwen4 requires).
#
# Modelfile per tier = the official library/qwen4 config, verbatim (fetched 2026-12-18 from registry.ollama.ai):
#   RENDERER qwen4 / PARSER qwen4 (config blob 8115ca07fd44: model_family qwen4exp, requires 0.40.21)
#   params = blob 448d29437397 (library/qwen4:35b-a3b-nvfp4; owner's choice 2026-12-18):
#   {"min_p":0,"presence_penalty":0,"repeat_penalty":1,"temperature":1,"top_k":20,"top_p":0.95}
# Declaring RENDERER / PARSER also stops `create` from mining the GGUF's jinja template for stop strings.
# FROM is the GGUF file itself (a FROM <ollama model> would inherit and merge the parent's params).
#
#   ollama_qwen4_push.sh smoke TIER      create TIER locally, check the written config/params, one CPU-only chat
#                                        (num_gpu 0: both GPUs are busy) with thinking; nothing pushed
#   ollama_qwen4_push.sh push TIER ...   create + check + push each tier, then :latest = LATEST (IQ4_XS)
#   ollama_qwen4_push.sh vision TIER ... vision-TIER (BF16 projector) + lvision-TIER (Q8_0 projector) for tiers already
#                                        pushed, FROM the tier's model blob in the store + the projector file; then
#                                        :vision / :lvision = LATEST. VSMOKE=1: first one CPU image chat on
#                                        vision-<first> (VSMOKE_KIND=lvision: on lvision-<first>); VSMOKE_ONLY=1 stops there.
# Projectors: $G/mmproj-BF16.gguf = convert_hf_to_gguf --mmproj of the BF16 release (b12386; tensors and metadata identical
# to library/qwen4's projector blob fa3362663e3f), $G/mmproj-Q8_0.gguf = the same with --outtype q8_0.
# Files: $G/Qwen4-27B-A3B-Coder-<TIER>.gguf, fetched from the HF repo when missing (and deleted after the push if
# fetched). Each push is checked by reading the registry's manifest + config back (renderer/parser/params). Lines OQ_*.
set -uo pipefail
Q=/mnt/sdc/ml/qwen4; G=$Q/gguf_27b; DL=$Q/ollama_dl; T=mannix/qwen4-27b-a3b-coder; REPO=ManniX-ITA/Qwen4-27B-A3B-Coder-GGUF
LATEST=${LATEST:-IQ4_XS}; L=$Q/ollama_push.log; X=(env XOLLAMA_HOST=127.0.0.1:22434 xollama)
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
gguf() { local f=$G/Qwen4-27B-A3B-Coder-$1.gguf; [ -s "$f" ] && { echo "$f"; return; }
  mkdir -p "$DL"; f=$DL/Qwen4-27B-A3B-Coder-$1.gguf
  [ -s "$f" ] || hf download "$REPO" "Qwen4-27B-A3B-Coder-$1.gguf" "Qwen4-27B-A3B-Coder-$1.gguf.sha256" --local-dir "$DL" > /dev/null 2>&1
  [ -s "$f" ] && (cd "$DL" && sha256sum -c --quiet "Qwen4-27B-A3B-Coder-$1.gguf.sha256") > /dev/null 2>&1 && echo "$f"; }
create() {  # TIER -> local model $T:TIER
  local f; f=$(gguf "$1") || true; [ -n "$f" ] || { say "OQ_FAIL $1: no verified GGUF"; return 1; }
  local mf=$DL/Modelfile.$1; mkdir -p "$DL"
  printf 'FROM %s\nRENDERER qwen4\nPARSER qwen4\nPARAMETER min_p 0\nPARAMETER presence_penalty 0\nPARAMETER repeat_penalty 1\nPARAMETER temperature 1\nPARAMETER top_k 20\nPARAMETER top_p 0.95\n' "$f" > "$mf"
  "${X[@]}" create "$T:$1" -f "$mf" >> "$L" 2>&1 || { say "OQ_FAIL $1: create"; return 1; }
  local p; p=$("${X[@]}" show "$T:$1" --parameters 2>&1 | tr -s ' ' | sort | tr '\n' ';')
  local m; m=$("${X[@]}" show "$T:$1" --modelfile 2>&1 | grep -E '^(RENDERER|PARSER)' | tr '\n' ' ')
  say "OQ_CREATED $1 from $(basename "$f") | $m| $p"
  case "$m" in *"RENDERER qwen4"*"PARSER qwen4"*) ;; *) say "OQ_FAIL $1: renderer/parser not written"; return 1;; esac
  case "$p" in *stop*) say "OQ_FAIL $1: a stop parameter was mined"; return 1;; esac
}
registry_check() {  # TIER: read the pushed manifest + config + params back (the push key's daemon is logged in)
  python3 - "$T" "$1" <<'PY'
import json, sys, urllib.request
t, tag = sys.argv[1], sys.argv[2]
A = "application/vnd.docker.distribution.manifest.v2+json"
def get(u, h=None):
    return urllib.request.urlopen(urllib.request.Request(u, headers=h or {}), timeout=60).read()
try:
    m = json.loads(get(f"https://registry.ollama.ai/v2/{t}/manifests/{tag}", {"Accept": A}))
except Exception as e:
    print(f"unreadable anonymously ({e}); a private model: check with a pull"); sys.exit(0)
cfg = json.loads(get(f"https://registry.ollama.ai/v2/{t}/blobs/{m['config']['digest']}"))
par = [l for l in m["layers"] if l["mediaType"].endswith("params")]
pj = json.loads(get(f"https://registry.ollama.ai/v2/{t}/blobs/{par[0]['digest']}")) if par else {}
ok = cfg.get("renderer") == "qwen4" and cfg.get("parser") == "qwen4" and pj == {"min_p": 0, "presence_penalty": 0,
     "repeat_penalty": 1, "temperature": 1, "top_k": 20, "top_p": 0.95}
print("OK" if ok else "BAD", cfg.get("model_family"), cfg.get("renderer"), cfg.get("parser"), json.dumps(pj, sort_keys=True))
sys.exit(0 if ok else 1)
PY
}
vcreate() {  # NAME TIER PROJECTOR -> local $T:NAME
  local man=/mnt/sdc/ollama/models/manifests/registry.ollama.ai/$T/$2 blob mf=$DL/Modelfile.$1
  blob=$(python3 -c "import json,sys;print([l['digest'] for l in json.load(open(sys.argv[1]))['layers'] if l['mediaType'].endswith('.model')][0].replace(':','-'))" "$man" 2>/dev/null)
  [ -n "$blob" ] && [ -s "/mnt/sdc/ollama/models/blobs/$blob" ] || { say "OQ_FAIL $1: no model blob for $2"; return 1; }
  printf 'FROM %s\nFROM %s\nRENDERER qwen4\nPARSER qwen4\nPARAMETER min_p 0\nPARAMETER presence_penalty 0\nPARAMETER repeat_penalty 1\nPARAMETER temperature 1\nPARAMETER top_k 20\nPARAMETER top_p 0.95\n' "/mnt/sdc/ollama/models/blobs/$blob" "$3" > "$mf"
  "${X[@]}" create "$T:$1" -f "$mf" >> "$L" 2>&1 || { say "OQ_FAIL $1: create"; return 1; }
  local sh p; sh=$("${X[@]}" show "$T:$1" 2>&1); p=$("${X[@]}" show "$T:$1" --parameters 2>&1 | tr -s ' ' | sort | tr '\n' ';')
  grep -qi vision <<<"$sh" || { say "OQ_FAIL $1: no vision capability"; return 1; }
  case "$p" in *stop*) say "OQ_FAIL $1: a stop parameter was mined"; return 1;; esac
  python3 - "$man" "/mnt/sdc/ollama/models/manifests/registry.ollama.ai/$T/$1" "$3" <<'PY' || { say "OQ_FAIL $1: layers"; return 1; }
import json, sys, hashlib
a, b = (json.load(open(p)) for p in sys.argv[1:3])
L = lambda m, k: [l["digest"] for l in m["layers"] if l["mediaType"].endswith("." + k)]
h = hashlib.sha256(open(sys.argv[3], "rb").read()).hexdigest()
ok = L(a, "model") == L(b, "model") and L(b, "projector") == ["sha256:" + h] and L(a, "params") == L(b, "params")
print("same model + params blob, projector", h[:12], "OK" if ok else "BAD"); sys.exit(0 if ok else 1)
PY
  say "OQ_VCREATED $1 = $2 model blob + $(basename "$3") | vision capability | $p"
}
case "${1:-}" in
  vision)
    shift; VIS=$G/mmproj-BF16.gguf; LVIS=$G/mmproj-Q8_0.gguf
    if [ "${VSMOKE:-0}" = 1 ]; then
      sv=${VSMOKE_KIND:-vision}; sp=$VIS; [ "$sv" = lvision ] && sp=$LVIS
      vcreate "$sv-$1" "$1" "$sp" || exit 1
      python3 - "$DL/vsmoke.png" <<'PY' || { say "OQ_FAIL vision smoke: test image"; exit 1; }
import struct, sys, zlib  # stdlib only (bs2 has no PIL): a red square left, a blue disc right, white ground
W, H = 480, 240
def px(x, y):
    if 20 <= x <= 200 and 20 <= y <= 220: return b"\xdc\x1e\x1e"
    if (x - 350) ** 2 + (y - 130) ** 2 <= 90 ** 2: return b"\x1e\x3c\xdc"
    return b"\xff\xff\xff"
raw = b"".join(b"\x00" + b"".join(px(x, y) for x in range(W)) for y in range(H))
ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
open(sys.argv[1], "wb").write(b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw, 9)) + ch(b"IEND", b""))
PY
      img=$(base64 -w0 "$DL/vsmoke.png")
      curl -s -m 2400 http://127.0.0.1:22434/api/chat -d "{\"model\":\"$T:$sv-$1\",\"stream\":false,\"think\":false,\"options\":{\"num_gpu\":0,\"num_ctx\":4096,\"num_predict\":300},\"messages\":[{\"role\":\"user\",\"content\":\"Describe the shapes in this image and their colours.\",\"images\":[\"$img\"]}]}" > "$DL/vsmoke.json"
      python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print('OQ_VSMOKE', d.get('done_reason'), (d.get('message',{}).get('content') or d.get('error') or '')[:500].replace(chr(10),' | '))" "$DL/vsmoke.json" | tee -a "$L"
      "${X[@]}" stop "$T:$sv-$1" > /dev/null 2>&1
      python3 -c "import json,sys;d=json.load(open(sys.argv[1]));c=(d.get('message',{}).get('content') or '').lower();sys.exit(0 if d.get('done_reason')=='stop' and 'red' in c and 'blue' in c else 1)" "$DL/vsmoke.json" \
        || { say "OQ_FAIL vision smoke: not done=stop with red + blue named; nothing pushed"; exit 1; }
      [ "${VSMOKE_ONLY:-0}" = 1 ] && { say "OQ_VSMOKE_PASS (smoke only, nothing pushed)"; exit 0; }
    fi
    for t in "$@"; do for v in vision lvision; do
      proj=$VIS; [ $v = lvision ] && proj=$LVIS
      vcreate "$v-$t" "$t" "$proj" || exit 1
      ok=0; for try in 1 2 3; do  # the registry's chunked upload can fail mid-blob (416 RANGE_INVALID); a re-push resumes
        "${X[@]}" push "$T:$v-$t" >> "$L" 2>&1 && { ok=1; break; }; say "OQ_RETRY $v-$t push attempt $try failed"; sleep 60; done
      [ $ok = 1 ] || { say "OQ_FAIL $v-$t: push (3 attempts)"; exit 1; }
      say "OQ_PUSHED $T:$v-$t registry: $(registry_check "$v-$t")"
    done; done
    if printf '%s\n' "$@" | grep -qx "$LATEST"; then for v in vision lvision; do
      "${X[@]}" cp "$T:$v-$LATEST" "$T:$v" >> "$L" 2>&1 && "${X[@]}" push "$T:$v" >> "$L" 2>&1 \
        && say "OQ_PUSHED $T:$v = $v-$LATEST registry: $(registry_check $v)" || { say "OQ_FAIL $v"; exit 1; }
    done; fi
    say "OQ_VDONE $*" ;;
  smoke)
    create "$2" || exit 1
    curl -s -m 1800 http://127.0.0.1:22434/api/chat -d "{\"model\":\"$T:$2\",\"stream\":false,\"think\":true,\"options\":{\"num_gpu\":0,\"num_ctx\":4096,\"num_predict\":1500},\"messages\":[{\"role\":\"user\",\"content\":\"Write a Python function that returns the n-th Fibonacci number iteratively. Code only.\"}]}" > "$DL/smoke.$2.json"
    python3 - "$DL/smoke.$2.json" <<'PY' | tee -a "$L"
import json, sys
d = json.load(open(sys.argv[1])); m = d.get("message", {})
print("OQ_SMOKE thinking %d chars, content %d chars, done %s, eval %s tok at %.1f tok/s" % (len(m.get("thinking") or ""),
      len(m.get("content") or ""), d.get("done_reason"), d.get("eval_count"), d.get("eval_count", 0) / max(d.get("eval_duration", 1) / 1e9, 1e-9)))
print("OQ_SMOKE content:", (m.get("content") or d.get("error") or "")[:400].replace("\n", " | "))
PY
    "${X[@]}" stop "$T:$2" > /dev/null 2>&1 ;;
  push)
    shift; tiers=("$@")
    for t in "${tiers[@]}"; do
      create "$t" || exit 1
      "${X[@]}" push "$T:$t" >> "$L" 2>&1 || { say "OQ_FAIL $t: push"; exit 1; }
      say "OQ_PUSHED $T:$t registry: $(registry_check "$t")"
      f=$DL/Qwen4-27B-A3B-Coder-$t.gguf; [ -e "$f" ] && rm -f "$f" "$f.sha256" && say "OQ_RM downloaded $(basename "$f") (copy is in the store)"
    done
    if printf '%s\n' "${tiers[@]}" | grep -qx "$LATEST"; then
      "${X[@]}" cp "$T:$LATEST" "$T:latest" >> "$L" 2>&1 && "${X[@]}" push "$T:latest" >> "$L" 2>&1 \
        && say "OQ_PUSHED $T:latest = $LATEST registry: $(registry_check latest)" || { say "OQ_FAIL latest"; exit 1; }
    fi
    say "OQ_DONE ${tiers[*]}" ;;
  *) sed -n 2,17p "$0"; exit 2 ;;
esac
