#!/bin/bash
# bm-926: push the Qwen4-27B-A3B-Coder ternary GGUFs (HF ManniX-ITA/Qwen4-27B-A3B-Coder-Ternary-GGUF) to ollama.com
# mannix/qwen4-27b-a3b-coder-ternary from bs2's xollama (127.0.0.1:22434, 0.40.25-xollama). xOllama/opencoti only.
# Owner 2026-12-24: tags PTQ1_0, PTQ1_0-IQ4NL, PQ2_0, PQ2_0-IQ4NL; NO separate mtp-/vision- tags: every tag = the GGUF (MTP
# head inside) + the Q8_0 vision projector; latest = PTQ1_0. Modelfile = ollama_qwen4_push.sh's (official library/qwen4
# renderer/parser/params) + FROM the projector.
# One tag at a time: create -> checks (renderer/parser written, no mined stop, vision capability, projector layer sha)
# -> [first tag: CPU smoke, text with thinking + one image; both GPUs run evals] -> push (3 tries) -> registry read-back
# -> xollama rm of the local tag (the bs2 store is on /mnt/sdc, kept >= 30 GB free). Lines OT_* in $L.
#   ollama_tern_push.sh TAG...      default: PTQ1_0 PTQ1_0-IQ4NL PQ2_0 PQ2_0-IQ4NL
set -uo pipefail
Q=/mnt/sdc/ml/qwen4; P=$Q/ternary_v2/export_run8/pub; PROJ=$P/mmproj-Qwen4-27B-A3B-Coder-Q8_0.gguf
T=mannix/qwen4-27b-a3b-coder-ternary; LATEST=PTQ1_0; DL=$Q/ollama_tern; L=$DL/push.log; X=(env XOLLAMA_HOST=127.0.0.1:22434 xollama)
FLOOR=${FLOOR_G:-30}; mkdir -p "$DL"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$L"; }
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

free_g() { df -BG --output=avail /mnt/sdc | tail -n 1 | tr -dc '0-9'; }
create() {  # TAG
  local f=$P/Qwen4-27B-A3B-Coder-Ternary-$1.gguf mf=$DL/Modelfile.$1
  [ -s "$f" ] && (cd "$P" && sha256sum -c --quiet "$(basename "$f").sha256") || { say "OT_FAIL $1: GGUF missing or sha mismatch"; return 1; }
  local need=$(( $(stat -c %s "$f") / 1000000000 + 2 + FLOOR ))
  [ "$(free_g)" -ge "$need" ] || { say "OT_FAIL $1: /mnt/sdc $(free_g)G free < ${need}G"; return 1; }
  printf 'FROM %s\nFROM %s\nRENDERER qwen4\nPARSER qwen4\nPARAMETER min_p 0\nPARAMETER presence_penalty 0\nPARAMETER repeat_penalty 1\nPARAMETER temperature 1\nPARAMETER top_k 20\nPARAMETER top_p 0.95\n' "$f" "$PROJ" > "$mf"
  "${X[@]}" create "$T:$1" -f "$mf" >> "$L" 2>&1 || { say "OT_FAIL $1: create"; return 1; }
  local sh p m; sh=$("${X[@]}" show "$T:$1" 2>&1); p=$("${X[@]}" show "$T:$1" --parameters 2>&1 | tr -s ' ' | sort | tr '\n' ';')
  m=$("${X[@]}" show "$T:$1" --modelfile 2>&1 | grep -E '^(RENDERER|PARSER)' | tr '\n' ' ')
  case "$m" in *"RENDERER qwen4"*"PARSER qwen4"*) ;; *) say "OT_FAIL $1: renderer/parser not written ($m)"; return 1;; esac
  case "$p" in *stop*) say "OT_FAIL $1: a stop parameter was mined"; return 1;; esac
  grep -qi vision <<<"$sh" || { say "OT_FAIL $1: no vision capability"; return 1; }
  python3 - "/mnt/sdc/ollama/models/manifests/registry.ollama.ai/$T/$1" "$f" "$PROJ" <<'PY' || { say "OT_FAIL $1: layers"; return 1; }
import json, sys
m = json.load(open(sys.argv[1])); L = lambda k: [l["digest"] for l in m["layers"] if l["mediaType"].endswith("." + k)]
sha = lambda p: "sha256:" + open(p + ".sha256").read().split()[0]
ok = L("model") == [sha(sys.argv[2])] and L("projector") == [sha(sys.argv[3])]
print("model + projector layers = the published files", "OK" if ok else f"BAD {L('model')} {L('projector')}"); sys.exit(0 if ok else 1)
PY
  say "OT_CREATED $1 | $m| vision | $p | $(grep -i -A3 '^  Model' <<<"$sh" | tr -s ' ' | tr '\n' ' ' | cut -c1-160)"
}
smoke() {  # TAG: CPU text (thinking) + image
  curl -s -m 2400 http://127.0.0.1:22434/api/chat -d "{\"model\":\"$T:$1\",\"stream\":false,\"think\":true,\"options\":{\"num_gpu\":0,\"num_ctx\":4096,\"num_predict\":1500},\"messages\":[{\"role\":\"user\",\"content\":\"Write a Python function that returns the n-th Fibonacci number iteratively.\"}]}" > "$DL/smoke.$1.json"
  python3 - "$DL/smoke.$1.json" <<'PY' | tee -a "$L"
import json, sys
d = json.load(open(sys.argv[1])); m = d.get("message", {})
print("OT_SMOKE thinking %d chars, content %d chars, done %s, eval %s tok at %.1f tok/s" % (len(m.get("thinking") or ""),
      len(m.get("content") or ""), d.get("done_reason"), d.get("eval_count"), d.get("eval_count", 0) / max(d.get("eval_duration", 1) / 1e9, 1e-9)))
print("OT_SMOKE content:", (m.get("content") or d.get("error") or "")[:300].replace("\n", " | "))
PY
  python3 -c "import json,sys;d=json.load(open(sys.argv[1]));m=d.get('message',{});sys.exit(0 if d.get('done_reason')=='stop' and m.get('thinking') and 'def ' in (m.get('content') or '') else 1)" "$DL/smoke.$1.json" \
    || { say "OT_FAIL text smoke $1: no thinking / no code / not done=stop"; return 1; }
  python3 - "$DL/vsmoke.png" <<'PY' || { say "OT_FAIL vision smoke: test image"; return 1; }
import struct, sys, zlib  # stdlib only: a red square left, a blue disc right, white ground
W, H = 480, 240
def px(x, y):
    if 20 <= x <= 200 and 20 <= y <= 220: return b"\xdc\x1e\x1e"
    if (x - 350) ** 2 + (y - 130) ** 2 <= 90 ** 2: return b"\x1e\x3c\xdc"
    return b"\xff\xff\xff"
raw = b"".join(b"\x00" + b"".join(px(x, y) for x in range(W)) for y in range(H))
ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
open(sys.argv[1], "wb").write(b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw, 9)) + ch(b"IEND", b""))
PY
  local img; img=$(base64 -w0 "$DL/vsmoke.png")
  curl -s -m 2400 http://127.0.0.1:22434/api/chat -d "{\"model\":\"$T:$1\",\"stream\":false,\"think\":false,\"options\":{\"num_gpu\":0,\"num_ctx\":4096,\"num_predict\":300},\"messages\":[{\"role\":\"user\",\"content\":\"Describe the shapes in this image and their colors.\",\"images\":[\"$img\"]}]}" > "$DL/vsmoke.json"
  python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print('OT_VSMOKE', d.get('done_reason'), (d.get('message',{}).get('content') or d.get('error') or '')[:400].replace(chr(10),' | '))" "$DL/vsmoke.json" | tee -a "$L"
  "${X[@]}" stop "$T:$1" > /dev/null 2>&1
  python3 -c "import json,sys;d=json.load(open(sys.argv[1]));c=(d.get('message',{}).get('content') or '').lower();sys.exit(0 if d.get('done_reason')=='stop' and 'red' in c and 'blue' in c else 1)" "$DL/vsmoke.json" \
    || { say "OT_FAIL vision smoke $1: not done=stop with red + blue named"; return 1; }
}
push() {  # TAG
  local ok=0; for try in 1 2 3; do "${X[@]}" push "$T:$1" >> "$L" 2>&1 && { ok=1; break; }; say "OT_RETRY $1 push attempt $try failed"; sleep 60; done
  [ $ok = 1 ] || { say "OT_FAIL $1: push (3 attempts)"; return 1; }
  local r; r=$(registry_check "$1") || { say "OT_FAIL $1: registry check $r"; return 1; }
  say "OT_PUSHED $T:$1 registry: $r"
}
tags=("$@"); [ ${#tags[@]} -eq 0 ] && tags=(PTQ1_0 PTQ1_0-IQ4NL PQ2_0 PQ2_0-IQ4NL)
say "OT_START ${tags[*]} xollama $(curl -s -m 10 http://127.0.0.1:22434/api/version) free $(free_g)G"
first=1
for t in "${tags[@]}"; do
  create "$t" || exit 1
  if [ $first = 1 ]; then smoke "$t" || exit 1; say "OT_SMOKE_PASS $t"; first=0; fi
  push "$t" || exit 1
  if [ "$t" = "$LATEST" ]; then "${X[@]}" cp "$T:$t" "$T:latest" >> "$L" 2>&1 && push latest || exit 1; "${X[@]}" rm "$T:latest" >> "$L" 2>&1; fi
  "${X[@]}" rm "$T:$t" >> "$L" 2>&1; say "OT_LOCAL_RM $t free $(free_g)G"
done
say "OT_DONE ${tags[*]}"
