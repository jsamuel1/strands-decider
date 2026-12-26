# Quantizing the Decider v2 decoder

**Status: no E4B quality or GPU memory result yet.** No quantized variant has passed or failed the guard. Keep the released bf16 model as the control; do not select a production quantizer from bit width or CPU fixture results.

## What is being compared

- **Checkpoint:** [`StrandsAgents/strands-decider-E4B-gemma4-v2-2611` at `1717bca`](https://huggingface.co/StrandsAgents/strands-decider-E4B-gemma4-v2-2611/tree/1717bca732ba4ef8c8c531fbc9875fafaf858811). Start with E4B; a 26B-A4B follow-up depends on this result. Quantize the already-merged release, not an adapter directory. Leave readout, norms, embeddings and non-decoder towers out of every conversion. The bf16 baseline and every variant use a bf16 projection; soft-cap, temperature and normalization use float32.
- **Layer scope:** the E4B safetensors header has 378 decoder-block weight matrices (4,000,317,440 elements), including key/value projections in KV-sharing blocks. This is a **file count**, not a count of executed linears. [`used_linears`](../training/quantize.py) selects the decoder's `nn.Linear` modules and skips shared K/V projections. Read the converted count from the run's `quantized_layers`.
- **Quality data:** [Typed Decisions at `e6596057`](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/tree/e65960574d6012a7d4bdb87bf624ad4c9f9ae5f1), train for fitting temperature (1,200 cases, 6,000 decisions); test for scoring (400 cases, 2,000 decisions). Checked the pinned Parquet files: no shared case ID or canonical JSON state. Each case has five questions. Record the actual row counts from `run`; the evaluator filters prompts above the model's length limit.
- **Quantizer data:** 2,048 synthetic training examples drawn with a fixed seed from `data/synthetic/{generated_v16,generated_v18,adequacy_gen,flips_v20}.jsonl` for the Hessian and GPTQ activation statistics. Test labels do not fit the quantizer or temperature. Once used to choose variants, this test set is a selection benchmark, not an independent final test of the winner.

## Run and freeze the guard

From the checkout with the `train` and `quant` extras installed, set `CK` to the pinned snapshot directory. For each model directory this command fits on train, scores the same test logits at the shipped and refitted temperatures, and measures single-request serving latency:

```bash
python -m evaluation.quant_bench run "$CK" --device cuda --batch-size 16 --out bf16-r1
```

Run this in three fresh processes (`bf16-r1`, `bf16-r2`, `bf16-r3`) on the same GPU model, software stack, batch size and splits. Use `python -m evaluation.quant_bench compare bf16-r1 bf16-r2 bf16-r3` to check repeat differences and the case-cluster bootstrap. Record the three `result.json` summaries and the following **numerical bounds before running the first quantized E4B checkpoint**:

- `ECE_max = ECE_r1 + max(0.010, repeat_range_ECE, 2 × baseline_ece_se)`. ECE is [`training.evaluate`'s 10-bin server-confidence ECE](../training/evaluate.py), not ECE of the top probability. The bootstrap resamples cases, not individual questions (2,000 draws).
- `accuracy_min = accuracy_r1 − max(0.010, repeat_range_accuracy, 2 × max(repeat_d_accuracy_se))`. Both ranges are max minus min across the **bf16** post-refit scores; both paired SEs are from **bf16 vs bf16**. Never use a variant's SE to widen its own tolerance.
- Pass only if both post-refit bounds hold on the same decisions. Keep a passing variant only if its **serving allocated bytes after load** are lower than the best retained model's. Report serving peak separately: a transient dequantization buffer can erase some or all of the resident saving.

**Frozen numeric bounds (2026-12-25 23:04:45 UTC, before any quantized E4B checkpoint was made):**

| | bf16 r1 / r2 / r3, post refit | Floor | Repeat range | 2 × SE | Bound |
|---|---|---|---|---|---|
| ECE | 0.0739 / 0.0739 / 0.0739 | 0.010 | 0 | **0.0165** | **ECE ≤ 0.0904** |
| Accuracy | 0.7420 / 0.7420 / 0.7420 | **0.010** | 0 | 0 | **accuracy ≥ 0.7320** |

The three runs gave identical scores, so there is no run-to-run noise to widen a bound: the ECE margin comes from which cases are in the test set (the bootstrap), and the accuracy margin is the 0.010 floor, an absolute tolerance rather than observed noise. As an outside check, the bf16 top-probability ECE at the shipped temperature is 0.0278, the 2.8-point gap that the model card reports.

Run order after freezing: CPTC K=4, CPTC K=3, torchao weight-only FP8, groupwise 4-bit GPTQ. Use [`training.quantize`](../training/quantize.py) to create each checkpoint, then the same `quant_bench run` command with its directory and a fresh `--out`. `--write-temperature` persists the refitted scalar to the variant's own config for serving; don't overwrite the original control. `quant_bench compare bf16-r1 <out>` adds paired differences and KL(bf16 ‖ variant). Test layer exclusions, mixed bit widths or refit size only as separately logged variants under the same bounds.

`StrandsDeciderModel.load(path)` installs `quant/` layers in the merged model. `strands-decider serve <path>` loads the same format. The PyTorch `per-forward` path stores packed codes and temporarily decodes each weight during its forward; `quant_mode="dequantized"` materializes bf16 weights at load. Neither is a fused kernel. `quant_disk_bytes` counts the packed weights file only: these checkpoint directories **also need the linked original model files**. It is not a standalone footprint or a measurement of GPU savings. Serving latency is p50/p95 across 30 single-case requests after three warm-ups, separate from batched evaluation throughput.

## E4B results log

Dashes mean **not measured**, not zero. Memory columns are serving allocated after load / peak allocated; both are allocator measurements, not total board VRAM. Accuracy and ECE are reported before / after the refit.

| Variant | Runtime | Resident / peak GiB | Quant file GiB | ECE pre / post | Accuracy pre / post | p50 / p95 s | Decision and reason |
|---|---|---|---|---|---|---|---|
| bf16 merged | bf16 | 14.22 / 14.33 | n/a | 0.1005 / 0.0739 | 0.7420 / 0.7420 | 0.104 / 0.106 | Control. Three runs with identical scores. |
| CPTC 4-bit | PyTorch per-forward | 8.71 / 9.57 | 1.84 | 0.1127 / 0.0887 | 0.7480 / 0.7480 | 3.181 / 3.190 | **Keep.** Passes: ECE 0.0887 against 0.0904, accuracy 0.7480 against 0.7320. The ECE margin is 0.0017. |
| CPTC 3-bit | PyTorch per-forward | — | — | — | — | — | Not run: same blocker. |
| FP8 | torchao | — | n/a (convert at load) | — | — | — | Not run: same blocker. |
| GPTQ 4-bit | PyTorch per-forward | — | — | — | — | — | Not run: same blocker. |

Hardware blocker: the local host reports zero CUDA devices, and no EC2 launch has produced a usable GPU host:

| Date (UTC) | Instance | Where | Result |
|---|---|---|---|
| 2026-12-12, 2026-12-13 | `g7e.12xlarge` | us-west-2a/b/c/d; us-east-1a/c/d; and each region with no zone named | `InsufficientInstanceCapacity` |
| 2026-12-25 | `g7e.8xlarge` | us-west-2a/b/c/d | `InsufficientInstanceCapacity` |
| 2026-12-25 | `p5.4xlarge` | us-west-2a/b/c/d | `InsufficientInstanceCapacity` |
| 2026-12-25 | `g7.8xlarge` (32 GB) | us-west-2a | Launched, but no measurement ran: the host could not reach the internet or S3 |

The `g7.8xlarge` sat in a public subnet of an account whose VPC Block Public Access is `block-ingress`, and its route table had no S3 endpoint route, so neither the packages nor the checkpoint could be copied to it. Check that a host in the target subnet can reach PyPI, Hugging Face and S3, or has another copy path, before paying for a GPU.

These are placement and network failures, not an OOM, a quality failure, or a missing checkpoint. It blocks every E4B step from the bf16 baseline on. Small CPU fixture tests validate format and load behavior only. Neither inference-time savings nor a disk-only saving for the complete E4B checkpoint has been measured.

## Claims checked

| Claim | Finding |
|---|---|
| Gemma 4 + `lora/` + `head.safetensors` | **Partly holds.** The E4B v2 release has a Gemma 4 backbone, merged model weights and a bf16 `readout.safetensors`; there is no adapter directory to merge a second time. See the pinned checkpoint and [`training/export_v2.py`](../training/export_v2.py). |
| `python -m training.evaluate calibrate <dir> --data <rows>` | **Holds.** For v2 it writes the global `temperature` into `decision_config.json`. `--split calib` is the CLI default, not a required extra flag. The benchmark uses the same fitter with an explicit, separate train split. |
| CPTC is within 0.07 bits of ideal and has the lowest KL | **Scoped paper result.** [Computed Permutation Trellis Coding, Muhammed Fatih Balın](https://huggingface.co/papers/2611.22019), [paper](https://arxiv.org/pdf/2611.22019): 3.93 effective bits on a Gaussian source at K=4, L=16. Lower KL than the tested QTIP codebooks on Llama 3.1 8B/70B Instruct is not a KL, ECE or accuracy result on Gemma. No author encoder/kernel link found on the paper page or in the paper. |
| Latest Neuron SDK includes CPTC | **Compiler names found; no usable public path identified.** AWS lists [Neuron 2.34.0, November 30, 2026](https://github.com/aws-neuron/aws-neuron-sdk/blob/300fb9d1dc0ec63a53a0ff94cccb2cbb44a92592/about-neuron/whats-new.rst). In the inspected [Neuron wheels](https://pip.repos.neuron.amazonaws.com/), `neuronx-cc` 2.29.16866.0 contains `Dtype CPTC1`…`CPTC7` and `DequantFmt CPTC` in `neuronxcc/starfish/lib/libwalrus.so`. These names are not an encoder, supported API, or runnable kernel. No exposed encoder or dequantization path was found in the inspected SDK/compiler/NKI sources and packages. |
| Needs custom GPU kernels unless on Trainium 4 | **Not for correctness.** Plain PyTorch can encode and decode the format. The paper's GPU timing used fused kernels; its Trn4 encoder timing was cycle-level simulation, not a silicon run. The inspected Neuron compiler exposes Trn1–3 targets; the local host has no Neuron device. GPU port throughput and the benefit of fusion on E4B remain unmeasured. |
| CPTC saves 75–80%; AWQ/GPTQ saves 70–75% | **Not verified for the model.** Ignoring metadata, 4 bits instead of 16 saves 75% of the *coded values*; 3 bits saves 81.25%. Embeddings, readout, other weights, allocator overhead and decode temporaries do not scale by those ratios. |
| FP8 on 205 linears shifts ECE by 0.006–0.015; smaller models drift more | **Unverified.** The file inventory is not 205 executed linears. Neither the ECE interval nor a cross-size ordering follows from the paper or CPU tests. |

### Port differences relevant to interpretation

The port uses a float32 reconstruction table rather than E2M5, two-sided randomized Hadamard conditioning, one scale per matrix, and a decision-readout Fisher (sampled-label NLL) rather than a next-token loss. Defaults target L=16, Q=6, T=256 and the paper's coefficient pairs, with fewer Lloyd samples and rounds. The earlier CPU Gaussian checks at L=8, 10 and 12 were format checks, not a reproduction of the L=16 paper number. The encoder keeps one cost per group of 2^K predecessor states and, on CUDA, compiles the trellis step with `torch.compile`; on CPU its codes are bit-identical to the direct Viterbi search, compiled or not, at L=16 for K=4 and K=3. Its GPU speed is unmeasured. See [`quant/cptc.py`](../src/strands_decider/quant/cptc.py) and [`training/quantize.py`](../training/quantize.py) for the recipe.
