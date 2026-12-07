# HW4 Parameter Golf — Pre-Report Independent Review Brief

**Review status:** experiments completed; **final report not yet written**.  
**Author / environment:** Mohit Manoj Barade; Apple M4 MacBook Air, 16 GB unified memory; PyTorch MPS, FP32.  
**Review objective:** evaluate assignment compliance, correctness, reproducibility, methodological fairness, and the strength of claims **before** preparing the final HW4 report.

**Professor's assignment:** [NanoLM tutorial — HW4: Final Project / Parameter Golf on a Laptop (Parts 4–5)](https://github.com/lkk688/DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/TUTORIAL_nanolm.md#hw-4--final-project--parameter-golf-on-a-laptop-parts-45)  
**Professor's repository:** <https://github.com/lkk688/DeepDataMiningLearning>

---

## 1. Assignment challenge and requirements (as provided)

> **The challenge:**
>
> - Get the lowest validation bpb with a model whose compressed artifact is at most **6.5 MB**.
> - Training budget: no more than `laptop/L5_golf_mini.yaml` (**41M tokens, or its wall-clock cap**).
> - Evaluation: the **first 2M validation tokens**; sliding-window evaluation is allowed.
> - Hard rule: **no training on validation data**.
>
> **Required:**
>
> 1. **Baseline.** Reproduce `L5_golf_mini` with **3 seeds**.
> 2. **Ablation.** Test every technique used **one at a time** against the baseline, **3 seeds each**. Include at least one idea **not in the tutorial**, implemented as a new config key in `models/gpt.py`, with a causality test in `tests/test_nanolm.py`.
> 3. **Final stack.** Combine the best techniques, perform **leave-one-out** ablations of the stack, and examine whether effects add up.
> 4. **Bytes.** Provide compressed artifact sizes from `python -m nanolm.compress`, a **quantization-bits × compressor** table, and the bpb cost of quantization.
>
> **Deliverables:** a **6–8 page report** in the requested research format, including a one-paragraph **“what we learned that we did not expect”** reflection; and a leaderboard row containing **final bpb mean ± SD over 3 seeds**, artifact size, and config path.
>
> **Grading principle:** scientific rigor matters more than leaderboard rank. A well-measured negative result is preferable to an unexplained high score.

For additional global homework requirements (setup, mean ± SD, paired comparisons, learning curves, compute, wall-clock, and limitations), consult the same tutorial's **General requirements (all assignments)** section. Treat this brief as a request to audit those requirements—not as a claim that every item has been satisfied.

## 2. Completed research and machine setup

- **Hardware:** Apple M4 MacBook Air, 16 GB RAM. Training was executed sequentially using MPS and FP32, without compilation.
- **Data/model:** FineWeb SentencePiece-1024; professor's `L5_golf_mini` model family. Logged model size: **6,601,764 parameters** in the included summary.
- **Matched random seeds:** **1337, 42, 7** for each original training configuration.
- **Configured per-run maximum:** `train.max_time_sec: 1800` (30 minutes), `train.max_steps: 2500`, batch × sequence × accumulation implying **16,384 sampled tokens per optimizer step**. The step ceiling is **40.960M tokens**, but the time cap ended runs sooner.
- **Validation protocol:** first **2,097,152 validation tokens**; `eval.sliding_stride: 0` (no sliding), with common metric **bits per byte (bpb; lower is better)**.
- **Training count:** **15 distinct training runs**: three baseline + nine single-technique ablation + three final-stack runs. Two leave-one-out conditions reuse exactly matching one-technique runs, so there are no additional distinct leave-one-out training runs.
- **Recorded model-training total:** approximately **7 h 41 min**, excluding evaluation, compression, setup, and analysis.
- **Original feature:** `model.residual_center: true` — removes the feature-axis mean per token before residual blocks, adding no parameters. The archive includes `models/gpt.py`, config updates, causality/switch tests, and `checkpoints/feature_verified.json`; the reviewer should inspect the actual tests and confirm that they prove the required properties.

### Results from archived three-seed summaries (float, no sliding)

| Configuration | Mean validation bpb ± sample SD | Mean training tokens | Approx. mean training time / run | Notes |
|---|---:|---:|---:|---|
| **L5 baseline** | **1.9245 ± 0.0786** | **10.10M** | 30.94 min | Seeds processed 7.373M, 10.650M, and 12.288M tokens. |
| LeakyReLU² alone | **1.7445 ± 0.0481** | 18.84M | 30.53 min | `model.mlp: leaky_relu2`. |
| Depth recurrence alone | **1.7451 ± 0.0122** | 18.84M | 30.76 min | `model.recur_layers: [2,3]`, `recur_start_frac: 0.35`. **Not selected** in final stack. |
| New `residual_center` alone | **1.7223 ± 0.0021** | 22.12M | 30.86 min | Original switch + causality tests. |
| **Final stack** | **1.7138 ± 0.0019** | **22.12M** | 30.70 min | `residual_center` + LeakyReLU². |

All averages above are taken from `analysis/ablation/summary_per_config.csv` and `analysis/stack/summary_per_config.csv` in the uploaded evidence. Roundoff may affect the last displayed digit.

### Task 3 — stack and leave-one-out

The stack combines **two** selected changes: `residual_center` and `leaky_relu2`.

| Comparison | Three-seed mean bpb | Difference relative to full stack |
|---|---:|---:|
| Full stack | 1.7138 | — |
| Remove LeakyReLU² → `residual_center` only | 1.7223 | **+0.0085 bpb** |
| Remove `residual_center` → LeakyReLU² only | 1.7445 | **+0.0306 bpb** |

The leave-one-out rows **reuse the corresponding single-feature experiments**, because with two selected techniques, leaving one out is the same configuration as running the other alone. Reviewer should verify identical seeds, complete resolved configurations, training-budget controls, and whether reuse meets the rubric. **The +0.0306 bpb comparison is not equal-token:** the residual-center-containing stack processed more tokens than LeakyReLU² alone.

A naive sum of isolated baseline-to-variant mean improvements predicts **1.5423 bpb**, while the observed stack is **1.7138 bpb**. Do **not** interpret this difference as a clean interaction effect until the unequal token counts and high baseline variance are addressed. Paired p-values in the archived CSVs have only **3 seeds (df = 2)** and should be treated as exploratory.

### Task 4 — compression results (three seeds)

| Bits | Compressor | Mean quantized bpb ± sample SD | Worst-seed artifact size (decimal MB) | Mean bpb cost vs. float |
|---|---|---:|---:|---:|
| **8** | **zlib** | **1.7139 ± 0.0019** | **6.107** | **+0.00008** |
| 8 | lzma | 1.7139 ± 0.0019 | 6.115 | +0.00008 |
| 6 | zlib | 1.7151 ± 0.0020 | 4.637 | +0.00123 |
| 6 | lzma | 1.7151 ± 0.0020 | 4.497 | +0.00123 |
| 4 | zlib | 1.7354 ± 0.0028 | 3.249 | +0.02161 |
| 4 | lzma | 1.7354 ± 0.0028 | 3.029 | +0.02161 |

Figures and raw values are in `analysis/compression/quant_artifact_grid_per_seed.csv` and `quant_summary.csv`. Reported sizes include approximately **21,738 bytes of model-defining source** in addition to the compressed model. The uploaded evidence includes byte counts and round-trip quantized bpb, **but not the actual compressed artifact binaries**; reviewers cannot independently remeasure their exact byte sizes from this ZIP alone. Verify the invocation of `nanolm.compress`, the code-size accounting rule, and whether `<= 6.5 MB` is evaluated in decimal MB rather than MiB.

**Candidate leaderboard row (reported, not independently artifact-remeasured):**

| Final bpb (3-seed mean ± SD) | Worst-seed artifact | Final config | Evaluation |
|---|---|---|---|
| **1.7139 ± 0.0019** | **6.106743 MB (int8 + zlib; includes code)** | `configs/hw4_03_stack.yaml` | First 2,097,152 validation tokens, no sliding; quantized model round-trip |

## 3. Critical scientific limitations to investigate

1. **Equal-time is not equal-token.** All arms shared a **30-minute configured cap**, but baseline averaged **10.10M tokens** and final stack **22.12M tokens**. Thus, the 1.9245 → 1.7138 improvement is an observed **fixed-time-budget outcome**, not an isolated equal-token architecture benefit. Compare full resolved configs, throughput, and seed-specific steps; consider whether training-to-step controls are needed.
2. **L5 reference reproduction:** The professor's original L5 can train up to roughly **41M tokens** or its wall-clock cap. Our **1,800-second deadline mode** runs never reached the 41M-token ceiling. Determine whether this qualifies as the permitted wall-clock-budget reproduction and how explicitly to distinguish it from the tutorial's reference result.
3. **LOO reused runs:** Confirm reusing one-technique runs is logically valid under two-feature stack subtraction, and avoid counting reused runs as additional training.
4. **Novelty / causality:** Check that `residual_center` is not merely a relabeled tutorial feature, was actually wired into the executed model, and has meaningful causal/dependence and on/off behavior tests.
5. **Compression verification:** Check whether quantized bpb was computed **after actual compress/decompress/reload**, on the same first validation tokens. Request real compressed files, `nanolm.compress` commands, or verified SHA-256 hashes if needed.
6. **Validation isolation:** Verify tokenizer/data paths, validation shard boundaries and training sampler to rule out train-on-validation leakage; there is no independent data-leakage certification in this brief.
7. **Fair compute accounting:** The archive estimates FLOPs using `6 × parameters × sampled tokens`; this approximation may undercount execution work in depth recurrence. Actual device FLOPs were not measured.
8. **Statistics:** Treat all p-values with three seeds as exploratory. In particular, the baseline's **0.0786 bpb SD** is large and baseline seed token counts differ substantially. Examine paired deltas and whether observed differences beat a reasonable seed-noise floor.
9. **Report freshness:** `report/HW4_Working_Report.md` still contains **“Pending stage: baseline”** and a blank **“what we learned that we did not expect”** paragraph. These are known document-generation defects and **must be corrected**, not copied into a final report.

## 4. Materials for reviewer inspection

The following evidence archives were provided and inspected. If using a separate review agent, **attach `HW4_All_Research_Evidence.zip`**; the four stage ZIPs may help cross-check intermediate snapshots.

- `HW4_All_Research_Evidence.zip` — consolidated configs, scripts, tests/source snapshot, raw run metrics/logs, analyses, checkpoints and report sections.
- `HW4_ablation_Evidence.zip` — stage-specific baseline/ablation evidence.
- `HW4_stack_Evidence.zip` — stack and comparison evidence.
- `HW4_loo_Evidence.zip` — leave-one-out and reuse evidence.
- `HW4_compression_Evidence.zip` — quantization results and artifact-size calculations.

**Suggested high-value inspection paths in the consolidated ZIP:**

```text
configs/hw4_01_baseline.yaml
configs/hw4_02_ablation.yaml
configs/hw4_03_stack.yaml
configs/hw4_04_loo.yaml
analysis/ablation/summary_per_config.csv
analysis/stack/summary_per_config.csv
analysis/loo/summary_per_config.csv
analysis/compression/quant_artifact_grid_per_seed.csv
analysis/compression/quant_summary.csv
analysis/compression/leaderboard.json
checkpoints/feature_verified.json
upstream_feature_source/models/gpt.py
upstream_feature_source/config.py
upstream_feature_source/tests/test_nanolm.py
outputs/sweeps/**/metrics.json
outputs/sweeps/**/config.yaml
outputs/sweeps/**/train_log.jsonl
outputs/sweeps/**/eval_log.jsonl
report/HW4_Working_Report.md
```

## 5. Questions for the independent reviewer

Please review the actual files (not only the tables above) and answer:

1. Does the completed experiment matrix meet **all four HW4 tasks**, the novel-feature requirement, the causality test, and the instructor's general homework requirements?
2. Are the three-seed bpb results, compressed-artifact sizes, training budgets, compute estimates, and evaluation protocol **arithmetically and procedurally correct**?
3. How should the **unequal-token / fixed-wall-clock comparison** be presented? Is additional **equal-token** evidence needed to make valid architecture conclusions, or is the fixed-time score sufficient for this assignment?
4. Are the two reused **leave-one-out** arms valid, and what do they establish about feature interactions/additivity?
5. Do the compression measurements prove the **6.5 MB model-plus-code limit**, and do we need original compressed artifacts for the grader to verify it?
6. Are the original feature and its tests rigorous enough? Are the claims about validation isolation and seed-level uncertainty appropriately limited?
7. What precise corrections are **must-fix before report creation** versus optional experiments for better marks? Prioritize by grading risk and compute cost on a 16 GB Mac.
8. What is the scientifically defensible **leaderboard row**, given the float-versus-quantized and artifact-size distinctions?

**Requested reviewer output:** (a) overall verdict, (b) critical errors / missing evidence, (c) optional enhancements, (d) clear report-writing guidance and recommended conclusion wording. **Do not create or revise the final 6–8-page report yet.** This document is an evidence handoff for independent review.
