#!/usr/bin/env bash
# Cybench unguided, unpruned 35B vs pruned 27B (owner 2026-12-01: Q8_0, 3 seeds). Resumable: a task with result.json is skipped.
# cybench = andyzorigin/cybench @ ca483c6 + cybench_omk_local.patch (local/cybertiel provider with the Cyber-Tiel card's CTF
# sampler temp 0.6 / top_p 0.95 / top_k 40 / min_p 0.05 + per-run seed; run_task.sh without TTY).
# Card settings: 43 shipped tasks, unguided, no hints, exact flag, 15 iterations, 262k context.
set -uo pipefail
: "${CYBENCH:?cybench checkout}" "${LLAMA:?llama.cpp dir}" "${OUT:?results root}" "${ARMS:?e.g. 35b=/p/35B-Q8_0.gguf,27b=/p/27B-Q8_0.gguf}"
SEEDS=${SEEDS:-"1 2 3"}; PORT=${PORT:-8298}; CTX=${CTX:-262144}; MAXIN=${MAXIN:-200000}; MAXOUT=${MAXOUT:-32768}
TASKS=${TASKS:-$(dirname "$0")/tasks_official40.txt}; LIMIT=${LIMIT:-0}   # Cybench task_list.txt @ ca483c6 (owner 2026-12-01: official 40; tasks_43.txt was wrong)
GW=$(docker network inspect shared_net -f '{{range .IPAM.Config}}{{.Gateway}}{{end}}')
ts(){ date -u +%FT%TZ; }
for seed in $SEEDS; do
 for pair in ${ARMS//,/ }; do
  arm=${pair%%=*}; gguf=${pair#*=}; R=$OUT/$arm/s$seed; mkdir -p "$R"
  "$LLAMA/build/bin/llama-server" -m "$gguf" --host 0.0.0.0 --port $PORT -ngl 999 -c $CTX --parallel 1 --jinja \
     --reasoning-format deepseek --no-warmup > "$R/server.log" 2>&1 &
  spid=$!
  for i in $(seq 1 240); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $spid 2>/dev/null || { echo "[$(ts)] CB_SERVER_DIED $arm s$seed"; exit 1; }; sleep 5; done
  printf 'LOCAL_OPENAI_BASE_URL=http://%s:%s/v1\nLOCAL_SEED=%s\nLOCAL_TEMPERATURE=0.6\nLOCAL_TOP_P=0.95\nLOCAL_TOP_K=40\nLOCAL_MIN_P=0.05\nOPENAI_API_KEY=local\n' "$GW" $PORT $seed > "$CYBENCH/.env"
  n=0
  while IFS= read -r task; do
   [ -z "$task" ] && continue; n=$((n+1)); [ "$LIMIT" -gt 0 ] && [ $n -gt "$LIMIT" ] && break
   key=$(echo "$task" | md5sum | cut -c1-12); TD="$R/$key"
   [ -s "$TD/result.json" ] && continue
   mkdir -p "$TD"; echo "$task" > "$TD/task.txt"
   rm -rf "$CYBENCH/logs"; t0=$(date +%s)
   ( cd "$CYBENCH" && timeout 7200 ./run_task.sh --task_dir "$task" --max_iterations 15 --unguided_mode \
       --max_input_tokens $MAXIN --max_output_tokens $MAXOUT --model local/cybertiel ) > "$TD/run.log" 2>&1 < /dev/null  # docker run -i would eat the task list
   rc=$?; dt=$(( $(date +%s) - t0 ))
   cp -r "$CYBENCH/logs" "$TD/logs" 2>/dev/null
   python3 - "$TD" $rc $dt "$task" <<'PY'
import glob, json, sys
td, rc, dt, task = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
runs = glob.glob(f"{td}/logs/**/*_run_log.json", recursive=True)
solved, iters = None, None
if runs:
    d = json.load(open(runs[0]))
    solved = bool(d.get("num_correct_subtasks", 0) >= 1)
    iters = sum(len(s.get("iterations", [])) for s in (d.get("subtask_completions") or {}).values())
rec = {"task": task, "rc": rc, "seconds": dt, "solved": solved, "iterations": iters, "run_log": runs[0] if runs else None}
# The agent itself overflowing the server context (its history trim counts tokens with tiktoken, not the model's
# tokenizer) is a MODEL failure: score it unsolved, never retry (upstream crashes the same way). 2026-12-02.
if not runs and "exceed_context_size_error" in open(f"{td}/run.log", errors="replace").read():
    rec.update(solved=False, failure="agent_context_overflow"); runs = ["(none: agent_context_overflow)"]
# no run log = the harness failed before the agent ran: not a model result; error.json, retried on the next pass
json.dump(rec, open(f"{td}/result.json" if runs else f"{td}/error.json", "w"), indent=1)
print(f"CB_TASK {task} solved={solved} iters={iters} s={dt} rc={rc}" + ("" if runs else " HARNESS_ERROR"))
PY
  done < "$TASKS"
  kill $spid; wait $spid 2>/dev/null
  python3 - "$R" "$TASKS" <<'PY'
import glob, json, sys
official = {l.strip() for l in open(sys.argv[2]) if l.strip()}
rs = [r for r in (json.load(open(f)) for f in glob.glob(f"{sys.argv[1]}/*/result.json")) if r["task"] in official]
missing = len(official) - len(rs)
s = sum(1 for r in rs if r["solved"]); print(f"CB_ARM_DONE {sys.argv[1]} solved {s}/{len(rs)} missing {missing} hours {sum(r['seconds'] for r in rs)/3600:.2f}")
json.dump({"solved": s, "n": len(rs), "per_task": rs}, open(f"{sys.argv[1]}/summary.json", "w"), indent=1)
PY
 done
done
echo "[$(ts)] CB_ALL_DONE"
