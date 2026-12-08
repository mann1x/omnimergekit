#!/bin/bash
# sampler_repush_ollama.sh -- owner 2026-12-08 22:23 CET: new sampler for Cyber-Tiel 27B Coder AND Neuromancer on the live ollama
# tags (:Q4_K_M :latest :vision-Q4_K_M :vision). Only the params change: each tag is pulled, re-created FROM itself with
#   temperature 0.8 / top_k 45 / top_p 0.95 / min_p 0 / repeat_last_n 96 / repeat_penalty 1.045 / presence_penalty 0 / draft_num_predict 3
# and pushed. Checks per tag: model (and projector) layer digests unchanged vs the registry before; local params == the new set;
# push confirmed by output (ollama push exits 0 on auth errors); registry params blob == the new set and model digest unchanged.
# NO ollama-cloud claim (registry pushes; owner 2026-12-07). Afterwards the tags are removed locally + orphan-blob GC. Lines SRO_*.
set -uo pipefail
PYH=/srv/ml/envs/envs/omnimergekit/bin/python; GCPY=/srv/ml/scripts/ollama_gc_orphans.py
W=/mnt/sdc/omk-model-optimizer/runs/ct_escape/sampler_repush; mkdir -p $W; LOG=$W/sampler_repush.log
AUTHMARK='need to be signed in|not authenticated|unauthorized|sign in to|push failed|forbidden|access denied|HTTP 401|status 401'
say(){ echo "[sro $(date -u +%FT%TZ)] $*" | tee -a $LOG; }
manifest(){ curl -s -H 'Accept: application/vnd.docker.distribution.manifest.v2+json' "https://registry.ollama.ai/v2/$1/manifests/$2"; }
layers(){ python3 -c "import json,sys; d=json.load(sys.stdin); print(' '.join(sorted(l['digest'] for l in d['layers'] if l['mediaType'].endswith(('.model','.projector')))))"; }
params_digest(){ python3 -c "import json,sys; d=json.load(sys.stdin); print(next((l['digest'] for l in d['layers'] if l['mediaType'].endswith('.params')), ''))"; }
CHECK='import json,sys; p=json.load(sys.stdin); w={"temperature":0.8,"top_k":45,"top_p":0.95,"min_p":0,"repeat_last_n":96,"repeat_penalty":1.045,"presence_penalty":0,"draft_num_predict":3}
bad={k:(p.get(k),v) for k,v in w.items() if p.get(k)!=v}; print("ok" if not bad else "bad %s" % bad)'
PARAMS='PARAMETER temperature 0.8
PARAMETER top_k 45
PARAMETER top_p 0.95
PARAMETER min_p 0
PARAMETER repeat_last_n 96
PARAMETER repeat_penalty 1.045
PARAMETER presence_penalty 0
PARAMETER draft_num_predict 3'
say "SRO_START"
for OL in mannix/cyber-tiel-coder-27b-a3b mannix/cyber-tiel-neuromancer-27b-a3b; do
  for tg in Q4_K_M vision-Q4_K_M latest vision; do
    before=$(manifest $OL $tg | layers); [ -n "$before" ] || { say "SRO_FAIL $OL:$tg no registry manifest"; exit 1; }
    ollama pull $OL:$tg > $W/pull.log 2>&1 || { say "SRO_FAIL pull $OL:$tg: $(tail -1 $W/pull.log)"; exit 1; }
    printf 'FROM %s\n%s\n' "$OL:$tg" "$PARAMS" > $W/Modelfile.${OL##*/}.$tg
    ollama create $OL:$tg-sampler2 -f $W/Modelfile.${OL##*/}.$tg > $W/create.log 2>&1 || { say "SRO_FAIL create $OL:$tg: $(tail -2 $W/create.log)"; exit 1; }
    ollama cp $OL:$tg-sampler2 $OL:$tg >> $W/create.log 2>&1 && ollama rm $OL:$tg-sampler2 >> $W/create.log 2>&1 || { say "SRO_FAIL cp $OL:$tg"; exit 1; }
    lp=$(curl -s http://127.0.0.1:11434/api/show -d "{\"model\":\"$OL:$tg\"}" | python3 -c "import json,sys; d=json.load(sys.stdin); p={}
for l in d.get('parameters','').splitlines():
    k,_,v=l.partition(' '); v=v.strip()
    try: v=int(v)
    except ValueError:
        try: v=float(v)
        except ValueError: pass
    p[k]=v
print(json.dumps(p))" | python3 -c "$CHECK")
    [ "$lp" = ok ] || { say "SRO_FAIL $OL:$tg local params $lp"; exit 1; }
    out=$(ollama push $OL:$tg 2>&1 | sed -e 's/\x1b\[[0-9;?]*[a-zA-Z]//g' -e 's/\r/\n/g' | grep -v '^[[:space:]]*$'); echo "$out" | tail -2 >> $W/push.log
    grep -qiE "$AUTHMARK" <<<"$out" && { say "SRO_FAIL auth on push $OL:$tg"; exit 3; }
    grep -qF "You can find your model at" <<<"$out" || { say "SRO_FAIL push $OL:$tg (no confirmation)"; exit 1; }
    m=$(manifest $OL $tg); after=$(layers <<<"$m"); pd=$(params_digest <<<"$m")
    [ "$after" = "$before" ] || { say "SRO_FAIL $OL:$tg model/projector layers changed: $before -> $after"; exit 1; }
    rp=$(curl -sL "https://registry.ollama.ai/v2/$OL/blobs/$pd" | python3 -c "$CHECK")
    [ "$rp" = ok ] || { say "SRO_FAIL $OL:$tg registry params $rp"; exit 1; }
    say "SRO_PUSHED $OL:$tg params $pd (model/projector unchanged: $after)"
  done
  for tg in Q4_K_M vision-Q4_K_M latest vision; do ollama rm $OL:$tg > /dev/null 2>&1; done
done
$PYH $GCPY --apply >> $W/gc.log 2>&1 || say "SRO_WARN orphan GC failed"
say "SRO_DONE 8 tags (Coder + Neuromancer x Q4_K_M latest vision-Q4_K_M vision) carry the 2026-12-08 sampler"
