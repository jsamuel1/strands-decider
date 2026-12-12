# Quantizing the v2 torso

The decoder's `nn.Linear` layers of a released v2 checkpoint, quantized in place, measured
against the bf16 checkpoint. The readout, the norms and the embeddings stay in bf16, and the
temperature is refitted after each step. Decider v2 reports calibrated probabilities, so
calibration error is the guard; accuracy is the second one.

Code:
- [`training/quantize.py`](../training/quantize.py) writes a quantized checkpoint.
- [`strands_decider/quant`](../src/strands_decider/quant) holds the formats and their layers.
- `StrandsDeciderModel.load(path, quant_mode=...)` and `strands-decider serve` load a quantized
  checkpoint.
- [`evaluation/quant_bench.py`](quant_bench.py) measures one checkpoint.

## Setup

- **Checkpoint**: `StrandsAgents/strands-decider-E4B-gemma4-v2-2611`, the operator's choice,
  with the 26B-A4B MoE after it. The release is already merged: it ships `model.safetensors`,
  `readout.safetensors` and `decision_config.json`, with no `lora/` and no `head.safetensors`.
  So "merge the LoRA first" has nothing left to do here.
- **Layers**: the decoder linears the model runs. In E4B's 18 KV-shared layers, `k_proj` and
  `v_proj` are built but never called, so they are left out. The expected count is 342 of the
  378 2-D decoder weights; the host run confirms it.
- **Data**, all disjoint:
  - Evaluation: Typed Decisions (`LocalLLaMA/typed-decisions` at `e6596057`, Apache-2.0),
    the test split of 400 cases and 2,000 decisions.
  - Temperature refit: its train split, 1,200 cases and 6,000 decisions.
  - Hessians and GPTQ's X^T X: 2,048 rows of the committed synthetic Examples
    (`data/synthetic/generated_v16.jsonl`, `generated_v18.jsonl`, `adequacy_gen.jsonl`,
    `flips_v20.jsonl`).
- **Pre / post recalibration**: "pre" uses the shipped temperature (1.4052 for E4B). "Post"
  uses a temperature fitted by NLL on the refit split, as `training.evaluate calibrate` fits
  a v2 checkpoint. The bf16 baseline gets the same refit, so every comparison is post
  against post and pre against pre.
- **Metrics** (`quant_bench run`, then `compare` against the baseline):
  - ECE as `training.evaluate` computes it: 10 bins, on the confidence the server reports.
  - Accuracy against the gold argmax, NLL, KL from gold, Brier, and ECE of the top
    probability (the benchmark scorer's).
  - KL(bf16 ‖ variant) per decision.
  - Torso weight bytes resident on the GPU, peak CUDA memory while evaluating, and the
    quantized layers' bytes on disk.
  - p50 and p95 latency of a single-case request through `SystemOneEngine.ask`.
- **Runtimes**: `per-forward` keeps the stored codes on the GPU and decodes each weight
  inside the forward, so the memory saving is real at inference and the decode costs time.
  `dequantized` decodes once at load, so it saves disk only. Each row of the log names the
  runtime it used. There is no fused CPTC kernel; the per-forward decode is plain PyTorch.
- **Serving**: a quantized checkpoint is a model checkpoint with a `quant/` folder, so
  `strands-decider serve <dir>` serves it as it is. The Transformers backend installs the
  quantized layers at load, in the per-forward runtime; `load_decision_engine(...,
  quant_mode="dequantized")` selects the other one. `StrandsDeciderModel.load(path,
  quant_mode=...)` is the evaluation path. In `training/tests/test_quantize.py` the two paths
  give the same answers, and per-forward matches dequantized to within 2e-3.

## Guard

The guard is fixed before the first quantized run and does not change during the climb.
bf16 evaluation is deterministic, so the baseline's run-to-run noise is checked (three runs,
identical outputs expected) rather than assumed. Sampling noise comes from a cluster
bootstrap over the 400 test cases (2,000 resamples), paired with the baseline.

A variant **passes** when both hold, post-recalibration:

1. ECE ≤ ECE(bf16) + max(0.010, 2·SE), where SE is the bootstrap standard error of bf16's ECE.
2. Accuracy ≥ accuracy(bf16) − max(0.010, 2·SE_Δ), where SE_Δ is the bootstrap standard
   error of the paired accuracy difference.

The floor of 0.010 is about a third of the 31B card's ECE of 0.033. Without the floor, a
very small SE would turn noise into failures. A variant is **kept** when it passes and uses
less resident memory than the best kept variant so far.

Numbers from the baseline (filled in before the first quantized run): ECE(bf16) = _,
SE = _, SE_Δ = _, so the ECE bound is _ and the accuracy bound is _.

## Results

| # | variant | runtime | torso GPU bytes | peak | disk (quant) | ECE pre | ECE post | acc post | KL to bf16 | p50 / p95 s | verdict | reason |
|---|---------|---------|-----------------|------|--------------|---------|----------|----------|------------|-------------|---------|--------|
| 0 | bf16 | — | | | — | | | | 0 | | baseline | |

## Deviations from the papers

| What | Paper | Here | Why |
|------|-------|------|-----|
| CPTC table entries | E2M5 | fp32 | No E2M5 kernel; the fp32 table bounds what the code can reach. |
| CPTC scale | per-matrix (YAQA's `Wscale`) | the same, loading factor 0.9 | As the paper's recipe. |
| Hessian loss | next-token KL to the bf16 model | decision-readout NLL of a label sampled from the model (true Fisher) | The model answers through its readout, not by generating tokens. |
| Hessian sequences | 65,536 | 2,048 | The YAQA paper reports 2K as enough. |
| Trellis | L=16, Q=6, T=256 | the same, Table 6 pairs | Keff 3.93 at K=4 on Gaussian samples (CPU check). |

## Pasted claims

| Claim | Status | Evidence |
|-------|--------|----------|
| `StrandsDeciderModel` wraps a Gemma 4 backbone, a PEFT LoRA adapter (`lora/`) and a readout head (`head.safetensors`) | **Does not hold for released v2.** The backbone part holds; the release is merged, with `readout.safetensors`. | The Hub file list of `strands-decider-E4B-gemma4-v2-2611` |
| `python -m training.evaluate calibrate <dir> --data <rows> ` writes a temperature into `decision_config.json` | **Holds.** It needs `--split calib` and writes only the global temperature for v2. | `training/evaluate.py`, `calibrate_checkpoint` |
| FP8 over "205 linear layers" | **The count does not hold for E4B**: 342 used decoder linears (378 built). The ECE shift of 0.006–0.015 is pending. | `used_linears` on the host |
| 4-bit AWQ/GPTQ saves 70–75% vs bf16 | **Holds for the linear bytes only.** E4B has 4.0B decoder-linear parameters and 4.0B others (2.8B per-layer embeddings), so 4-bit linears save about 37% of the whole model. | Parameter count of the checkpoint |
| More drift on E2B/E4B than 12B/31B | Not checked: only E4B (then 26B-A4B) is in scope. | |
| CPTC within 0.07 bits of ideal at 4-bit | **Holds** on Gaussian samples: Keff 3.93 at L=16, K=4. | `tests/test_quant.py`, card evidence |
| CPTC needs custom CUDA/Triton dequantization kernels | **Holds for speed, not for correctness.** The decode is two multiplies and a 127-entry table lookup, and runs here in plain PyTorch inside each forward. | `strands_decider/quant/runtime.py` |
