# HW4 — Parameter Golf on an Apple Silicon laptop

**Live research report: cumulative, evidence-backed sections (NOT submission-ready until all tasks pass review).**

Reference: https://github.com/lkk688/DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/TUTORIAL_nanolm.md
Budget mode: shortened equal-cap deadline experiment; training cap 1800 seconds per configuration,
maximum 2,500 optimizer steps × 16,384 tokens = 40,960,000 sampled tokens.

## Question and hypothesis

Can matched-budget architecture changes and post-training compression improve validation bpb while meeting a 6.5 MB compressed model-plus-code limit? We test each intervention independently with three paired seeds and preserve negative results.

## Setup

FineWeb SentencePiece-1024; the upstream L5 6×384 GPT baseline; 3 seeds (1337, 42, 7); MPS/FP32, sequential train shards, separate validation shards; first 2,097,152 validation tokens. Compute is approximated as 6 × total parameters × observed sampled tokens and is not GPU-measured.
Periodic validation uses fewer tokens than final evaluation; curves must not be numerically substituted for final bpb.

## Research iterations

| Iteration | Name in repo | What it is |
|---|---|---|
| 1 | `HW4_Iteration_01_*` | Initial 30-minute pilot — throughput confound discovered |
| 2 | `HW4_Iteration_02_Results/` + `HW4_Iteration_02_Tools/` | Matched 1,350-step experiments — valid architecture comparisons |
| 3 | `HW4_Iteration_03_Full_L5_Evidence.zip` / `optional_full_L5/` | Full L5 baseline reproduction — 2,500 steps, three seeds |
| 4 | `corrected_compression_review/` | Corrected quantization and sliding-window evaluation |

Keep Iteration 3 scores in a **separate** section from the Iteration 2 equal-step ablations.

## Results and stage-by-stage analysis

> Pending stage: baseline. No results are implied.

## Task 2 - Isolated feature ablations

*Verified data at 2026-12-05T19:45:07-08:00 from run folders, with the same `1800`-second training cap and seeds `[1337, 42, 7]`.*

| Arm | Final bpb mean | SD | Seeds | Paired Δ bpb | Paired p (expl.) | Train min/run | Tokens (M) | Est. PFLOPs | Int8 fits 6.5MB? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| residual_center | 1.7223 | 0.0021 | 3 | -0.2022 | 0.0458 | 30.9 | 22.12 | 0.876 | yes |
| leaky_relu2 | 1.7445 | 0.0481 | 3 | -0.1800 | 0.0120 | 30.5 | 18.84 | 0.746 | yes |
| depth_recur | 1.7451 | 0.0122 | 3 | -0.1794 | 0.0646 | 30.8 | 18.84 | 0.746 | yes |
| baseline | 1.9245 | 0.0786 | 3 | n/a | n/a | 30.9 | 10.10 | 0.400 | yes |

**Same-seed bpb changes versus L5 baseline** (negative means improvement):

| Arm | Δ seed 1337 | Δ seed 42 | Δ seed 7 |
| --- | --- | --- | --- |
| leaky_relu2 | -0.21213 | -0.14363 | -0.18425 |
| depth_recur | -0.27466 | -0.12191 | -0.14169 |
| residual_center | -0.28936 | -0.14040 | -0.17676 |


The main validation endpoint is the first 2,097,152 validation tokens, no sliding window.
Baseline seed SD is 0.07858 bpb; roughly twice this is 0.15716 bpb. This is a descriptive noise screen, not a confidence interval.
Estimated PFLOPs use 6 × total parameters × *observed* training tokens; depth recurrence adds execution work not captured by this approximation.
The three-seed paired t-test has df=2; p-values are exploratory and claims smaller than roughly 2× observed seed SD are unresolved.
Token throughput/step counts can differ between arms under a wall-clock cap; check them before attributing a difference solely to architecture.

**Hypotheses.** Test LeakyReLU², depth recurrence, and the new residual_center switch independently, with the *same* baseline, seeds, and budget.
**Novel feature.** `model.residual_center` removes the per-token feature-axis mean immediately before the residual blocks. It changes no sequence-token dependencies and adds no parameters. The appended causality and switch-effect tests must pass.
**Interpretation.** A nominal three-seed gain below 2× the observed noise floor remains unresolved. Negative results are valid HW4 evidence.

![ablation bpb curves](../analysis/ablation/curves.png)
![ablation summary with errors](../analysis/ablation/bars.png)

## Task 3 - Chosen final stack

*Verified data at 2026-12-05T21:22:15-08:00 from run folders, with the same `1800`-second training cap and seeds `[1337, 42, 7]`.*

| Arm | Final bpb mean | SD | Seeds | Paired Δ bpb | Paired p (expl.) | Train min/run | Tokens (M) | Est. PFLOPs | Int8 fits 6.5MB? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stack | 1.7138 | 0.0019 | 3 | -0.2107 | 0.0445 | 30.7 | 22.12 | 0.876 | yes |
| residual_center | 1.7223 | 0.0021 | 3 | -0.2022 | 0.0458 | 30.9 | 22.12 | 0.876 | yes |
| leaky_relu2 | 1.7445 | 0.0481 | 3 | -0.1800 | 0.0120 | 30.5 | 18.84 | 0.746 | yes |
| depth_recur | 1.7451 | 0.0122 | 3 | -0.1794 | 0.0646 | 30.8 | 18.84 | 0.746 | yes |
| baseline | 1.9245 | 0.0786 | 3 | n/a | n/a | 30.9 | 10.10 | 0.400 | yes |

**Same-seed bpb changes versus L5 baseline** (negative means improvement):

| Arm | Δ seed 1337 | Δ seed 42 | Δ seed 7 |
| --- | --- | --- | --- |
| leaky_relu2 | -0.21213 | -0.14363 | -0.18425 |
| depth_recur | -0.27466 | -0.12191 | -0.14169 |
| residual_center | -0.28936 | -0.14040 | -0.17676 |
| stack | -0.30002 | -0.14696 | -0.18498 |


The main validation endpoint is the first 2,097,152 validation tokens, no sliding window.
Baseline seed SD is 0.07858 bpb; roughly twice this is 0.15716 bpb. This is a descriptive noise screen, not a confidence interval.
Estimated PFLOPs use 6 × total parameters × *observed* training tokens; depth recurrence adds execution work not captured by this approximation.
The three-seed paired t-test has df=2; p-values are exploratory and claims smaller than roughly 2× observed seed SD are unresolved.
Token throughput/step counts can differ between arms under a wall-clock cap; check them before attributing a difference solely to architecture.

**Selected features.** residual_center, leaky_relu2.
**Additivity test.** Baseline + sum of isolated shifts predicts 1.5423 bpb; measured stack 1.7138 bpb. Difference (actual − additive prediction): 0.17152 bpb.
Stack/baseline comparisons use the same no-sliding bpb metric. Do not claim additive benefits from a result with high seed uncertainty.

![stack bpb curves](../analysis/stack/curves.png)
![stack summary with errors](../analysis/stack/bars.png)

## Task 3 - Leave-one-out causality

*Verified data at 2026-12-05T21:22:15-08:00 from run folders, with the same `1800`-second training cap and seeds `[1337, 42, 7]`.*

| Arm | Final bpb mean | SD | Seeds | Paired Δ bpb | Paired p (expl.) | Train min/run | Tokens (M) | Est. PFLOPs | Int8 fits 6.5MB? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stack | 1.7138 | 0.0019 | 3 | -0.2107 | 0.0445 | 30.7 | 22.12 | 0.876 | yes |
| residual_center | 1.7223 | 0.0021 | 3 | -0.2022 | 0.0458 | 30.9 | 22.12 | 0.876 | yes |
| loo_without_leaky_relu2 | 1.7223 | 0.0021 | 3 | -0.2022 | 0.0458 | 30.9 | 22.12 | 0.876 | yes |
| leaky_relu2 | 1.7445 | 0.0481 | 3 | -0.1800 | 0.0120 | 30.5 | 18.84 | 0.746 | yes |
| loo_without_residual_center | 1.7445 | 0.0481 | 3 | -0.1800 | 0.0120 | 30.5 | 18.84 | 0.746 | yes |
| depth_recur | 1.7451 | 0.0122 | 3 | -0.1794 | 0.0646 | 30.8 | 18.84 | 0.746 | yes |
| baseline | 1.9245 | 0.0786 | 3 | n/a | n/a | 30.9 | 10.10 | 0.400 | yes |

**Same-seed bpb changes versus L5 baseline** (negative means improvement):

| Arm | Δ seed 1337 | Δ seed 42 | Δ seed 7 |
| --- | --- | --- | --- |
| leaky_relu2 | -0.21213 | -0.14363 | -0.18425 |
| depth_recur | -0.27466 | -0.12191 | -0.14169 |
| residual_center | -0.28936 | -0.14040 | -0.17676 |
| stack | -0.30002 | -0.14696 | -0.18498 |
| loo_without_residual_center | -0.21213 | -0.14363 | -0.18425 |
| loo_without_leaky_relu2 | -0.28936 | -0.14040 | -0.17676 |


The main validation endpoint is the first 2,097,152 validation tokens, no sliding window.
Baseline seed SD is 0.07858 bpb; roughly twice this is 0.15716 bpb. This is a descriptive noise screen, not a confidence interval.
Estimated PFLOPs use 6 × total parameters × *observed* training tokens; depth recurrence adds execution work not captured by this approximation.
The three-seed paired t-test has df=2; p-values are exploratory and claims smaller than roughly 2× observed seed SD are unresolved.
Token throughput/step counts can differ between arms under a wall-clock cap; check them before attributing a difference solely to architecture.

**Leave-one-out status.** Exact already-measured isolated ablations are reused because removing one of two chosen techniques leaves the other alone (same config, seed, budget).
Compare stack to each leave-one-out row at the same seed; the change estimates that feature’s marginal contribution *inside the stack*, not its isolated main effect.



## Task 4 - Compressed artifact study

*Verified data at 2026-12-05T21:45:01-08:00 from run folders, with the same `1800`-second training cap and seeds `[1337, 42, 7]`.*

| Bits | Compressor | Mean bpb | SD | Max total artifact MB | Fits all seeds? | Mean cost Δ bpb |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | zlib | 1.7139 | 0.0019 | 6.107 | yes | 0.0001 |
| 8 | lzma | 1.7139 | 0.0019 | 6.115 | yes | 0.0001 |
| 6 | lzma | 1.7151 | 0.0020 | 4.497 | yes | 0.0012 |
| 6 | zlib | 1.7151 | 0.0020 | 4.637 | yes | 0.0012 |
| 4 | lzma | 1.7354 | 0.0028 | 3.029 | yes | 0.0216 |
| 4 | zlib | 1.7354 | 0.0028 | 3.249 | yes | 0.0216 |

**Verified leaderboard row (no-sliding):** mean bpb 1.7139 ± 0.0019 (3 seeds); worst-seed artifact 6.107 MB including code; format int8 + zlib; stack sweep `hw4_03_stack.yaml`.

Quantization cost is compared with floating-point no-sliding bpb on the same validation token window. A floating-point stride-128 result is *not* a measured quantized/sliding score.
Size limit uses **decimal MB**: model bytes plus model-defining source code bytes; the compressor tool alone reports only the model blob.
![Compression size versus bpb](../analysis/compression/quant_size_vs_bpb.png)

## Conclusion and limitations

Only completed experiments and validated artifacts count. Small improvements require uncertainty checks. The three seeds share a fixed sequential FineWeb shard order, so this does not capture variance in data order. Wall-clock capped arms may process different numbers of tokens. Model selection on validation may overfit selection. The compression leaderboard must pass the 6.5 MB total artifact check; quantization and sliding metrics must not be conflated.

## What we learned that we did not expect

To be written from the completed experimental record, not before results exist.

## Reproducibility

The project stores sweep YAMLs, full resolved configs, git/dirtiness metadata, logs, metrics, the new `residual_center` source patch and its causality test, plotting code and stage analysis. The run metadata is the training-time source record; later Git commits must not be presented as identical to the original runtime environment. Checkpoints and raw datasets are local only.
