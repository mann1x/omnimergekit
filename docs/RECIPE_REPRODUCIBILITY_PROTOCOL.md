# Recipe reproducibility protocol

_Owner rule 2026-12-01: "we need to be sure every time everything to reproduce, evals, scripts, are saved in the repo."_

**Why.** The published Ornith-1.5-27B-A3B-Coder could not be reproduced from this repo: its drop-map and build commands
lived only in a pod script (`p4p5_pipeline.sh`) that was never committed. Recovering them took a grid search against the
shipped map (2026-12-01). The Qwen3.6 coder maps had the same defect (STATE.md recorded wrong weights; three maps are still
unrecovered). A model we publish without its exact commands is not reproducible, and its card is not verifiable.

## The rule
Nothing is published, compared or reused unless **everything needed to rerun it is in this repo**:

1. **Scripts, as run.** Every script that produced an artifact is committed — run-host / pod copies included
   (`recipes/<recipe>/runhost/`), byte-for-byte as they ran, not a tidied rewrite. A pod or bs2 script that exists only
   on the host is a defect: copy it into the recipe before the host is torn down.
2. **Exact commands.** Every artifact carries the command that made it:
   - producers write a provenance sidecar via `tools/omk_provenance.py` (`<artifact>.provenance.json`, or
     `<dir>/omk_provenance.json` for a model dir): argv, cwd, script sha256, git rev + dirty flag, input sha256s, output
     sha256, UTC time. Wired today: `make_drop_map.py`, `expert_drop_qwen35b.py`. Any new producer (map builders, mergers,
     quantizers, corpus builders) gets the same two lines.
   - each recipe has a `run_recipe.sh` (or numbered `pN_*.sh`) chaining every step in order with every argument —
     no `…`, no `<F>`, no "same as before".
3. **Inputs pinned.** HF sources by revision sha; corpora and templates committed (or, if large, path + sha256 in the
   README and the sidecar); chat templates byte-exact with their sha.
4. **Evals.** Eval runs go through `eval/omk_eval.py` templates (`eval/EVAL_PROTOCOL.md`); the template, sampler profile,
   the serve command/flags and the scorer version are committed, and the per-bench `summary.json` (+ the release-notes
   table built from it) lands in the repo next to the recipe or under `eval/`. Custom benches (e.g. Cybench runs) commit
   their driver, task list and per-task results.
5. **README per recipe** with: source + revision, template, the step table, results, known defects, and how to reproduce.
6. **Recovered ≠ recorded.** When a command is recovered after the fact, say so in the README and the sidecar `note`,
   with the evidence (byte/content-identical regeneration).

## The gate
`python scripts/test_recipe_provenance.py` fails when a `recipes/**/drop_map_*.json` has no sidecar (or its sidecar's
output sha no longer matches) or a recipe dir has no README. `recipes/PROVENANCE_LEGACY.txt` is a **frozen** list of the
pre-2026-12-01 artifacts with where their command is (or `UNRECOVERED`); nothing new may be added to it. Run the gate
before every commit that touches `recipes/` and before any publish.

## Checklist before a publish or a host teardown
- [ ] all run-host scripts copied into `recipes/<recipe>/runhost/`, diffed against the host copy
- [ ] `run_recipe.sh` replays the chain; drop map regenerates byte-identically (cmp)
- [ ] sidecars present for maps and the built model dir; `test_recipe_provenance.py` OK
- [ ] eval templates/sampler/serve flags/scorer + summary.json committed
- [ ] README updated (source revision, template sha, results, defects)
