# HW4 corrective comparison

**Do not compare 1800-second original runs to 5400-second corrected runs as matched experiments.**
All scores below are the first 2,097,152 validation tokens, without sliding.

| Arm | Complete 1350-step seeds | Mean bpb | SD bpb | Mean tokens |
|---|---:|---:|---:|---:|
| baseline | 3/3 | 1.722373 | 0.008777 | 22118400 |
| leaky_relu2 | 3/3 | 1.713399 | 0.003648 | 22118400 |
| residual_center | 3/3 | 1.722570 | 0.002438 | 22118400 |
| stack | 3/3 | 1.714013 | 0.001851 | 22118400 |
| depth_recur | 0/3 | -- | -- | -- |

## Matched paired deltas (new protocol only)

| Arm versus baseline | Matched seeds | Individual bpb deltas | Mean delta |
|---|---:|---|---:|
| leaky_relu2 | 3 | s7 -0.014976; s42 -0.005646; s1337 -0.006299 | -0.008974 |
| residual_center | 3 | s7 -0.007846; s42 +0.002148; s1337 +0.006289 | +0.000197 |
| stack | 3 | s7 -0.017087; s42 -0.003021; s1337 -0.004971 | -0.008360 |
| depth_recur | 0 | -- | -- |

## Leave-one-out effects inside the stack

| Removed from stack | Matched seeds | Per-seed stack minus LOO bpb | Mean delta |
|---|---:|---|---:|
| leaky_relu2 | 3 | s7 -0.009241; s42 -0.005170; s1337 -0.011260 | -0.008557 |
| residual_center | 3 | s7 -0.002112; s42 +0.002625; s1337 +0.001328 | +0.000614 |

Interpretation rules:
- An early time-capped run is NOT comparable to a 1350-step run. Do not silently include it.
- No p-values or 2x-baseline-SD screens are carried over from the confounded original work.
- Three seeds are exploratory. Report paired differences and uncertainty, not proven causality from p-values.
- Even matched new runs share the same validation set for selection and reporting; disclose selection bias.
- L5 full reproduction (2500 steps, or capped at 5400 sec) is a separate question.

