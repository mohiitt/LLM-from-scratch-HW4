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
