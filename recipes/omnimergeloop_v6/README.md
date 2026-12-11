# OmnimergeLoop-v6: loop adapter retrained on Omnimerge-v6 (bm-918)

This recipe retrains the recurrent-depth loop adapter (the [loopedqwen](https://github.com/jasontitus/loopedqwen)
gated-workspace architecture) on Qwen3.8-27B-Omnimerge-v6's own traffic. That adapter ships in
[Qwen3.8-27B-OmnimergeLoop-v6](https://huggingface.co/ManniX-ITA/Qwen3.8-27B-OmnimergeLoop-v6) and
[-MTP-GGUF](https://huggingface.co/ManniX-ITA/Qwen3.8-27B-OmnimergeLoop-v6-MTP-GGUF).

Every checkpoint, log and eval of the run is in the HF dataset
[ManniX-ITA/Qwen3.8-27B-OmnimergeLoop-v6-assets](https://huggingface.co/datasets/ManniX-ITA/Qwen3.8-27B-OmnimergeLoop-v6-assets).

## Code

- Trainer and evaluator: [omk-model-optimizer](https://github.com/mann1x/omk-model-optimizer), `omk_qad/loop/`, at
  commit `093c92a6c`. It is a PyTorch port of the upstream MLX loop adapter (`python -m omk_qad.loop.train`).
- GGUF converter: opencoti `scripts/looped/convert-looped-adapter.py`. Re-converting upstream `ckpt_200` with it is
  byte-identical to the published v3.1 adapter GGUF.

## Inputs

- Base: `ManniX-ITA/Qwen3.8-27B-Omnimerge-v6`, bf16 safetensors, frozen.
- Data: the v6 on-policy corpus `corpus_v1`, i.e. `train.roles.jsonl` / `eval.roles.jsonl`: token ids plus a role per
  token, with loss on the assistant tokens. It is the same corpus as the v6 on-policy K-FAC/QAD tiers.

## Steps (run on one 96 GB GPU)

| step | script | what |
|---|---|---|
| 0 | `nllp.sh` → `bm918_nll_probe.py`, `nllp_sum.py`, `pack_nll.py`, `tok_canon.py`, `chunk_text.py` | attribution: the zero-shot v3.1 adapter's NLL on v6's own output by position bucket. Result: T=2 is worse than T=1 by 0.0099 |
| 1 | `bm918_train_ab.sh` | phase A, 150 steps, zero-init, LoRA frozen; gate (T=2 < T=1 and max \|tanh gs\| ≥ 0.08); then phase B, 210 steps from A's final, LoRA on, anchor dropout 0.25, margin 0.35. Drain with `echo drain > <run>/control`; a rerun resumes |
| 2 | `bm918_fullval.sh` | full held-out validation (154 windows at 16k, 607,880 scored tokens) of B's best and final checkpoints |
| 3 | conversion (below) | safetensors → adapter GGUF (T=3, LoopCD omega 0.15, ref prev) |
| — | `bm918_loop_chain.sh` | the chain that ran parity, then step 0, on the GPU |

Conversion, as run:

```bash
python opencoti_conv/scripts/looped/convert-looped-adapter.py runs/v6loop_b/final.safetensors gguf/looped-v6loop-b210.gguf
```

## Result (full held-out validation, NLL nats/token, gain = T=1 − T=k)

| adapter | T=1 | T=2 (gain) | T=3 (gain) |
|---|---|---|---|
| upstream v3.1 `ckpt_200`, zero-shot | 0.45352 | 0.46340 (−0.00988) | 0.46292 (−0.00940) |
| retrained, phase B step 210 (shipped) | 0.45352 | 0.44485 (+0.00867) | 0.44462 (+0.00890) |

Shipped files: adapter GGUF sha256 `07dbdc722127e9fc…`, safetensors sha256 `c3577241505b4c1f…`.

The scripts carry bs2 paths (`/mnt/sdc/ml/bm918_loop`, `/mnt/sdc/omk-model-optimizer/...`). Change the variables at
the top of each script to run them elsewhere.
