# Original study: paired early-step training loss diagnostic

**NOT validation bpb.** Same seeds, same logged optimizer steps, with original learning rate still 0.04.
The original 30-minute cap caused different token totals and LR warmdown timings. These early-step differences are descriptive.

| Feature | Seed | Matched checkpoints | Mean delta train loss (nats/token) | Approx bpb equivalent (NOT val) |
|---|---|---:|---:|---:|
| leaky_relu2 | 1337 | 6 (50-300) | -0.011732 | -0.007038 |
| leaky_relu2 | 42 | 7 (50-350) | -0.014303 | -0.008580 |
| leaky_relu2 | 7 | 7 (50-350) | -0.015190 | -0.009112 |
| residual_center | 1337 | 6 (50-300) | -0.002649 | -0.001589 |
| residual_center | 42 | 7 (50-350) | -0.002947 | -0.001768 |
| residual_center | 7 | 7 (50-350) | -0.008901 | -0.005339 |
| stack | 1337 | 6 (50-300) | -0.013656 | -0.008192 |
| stack | 42 | 7 (50-350) | -0.016838 | -0.010101 |
| stack | 7 | 7 (50-350) | -0.022552 | -0.013528 |
| depth_recur | 1337 | 6 (50-300) | -0.000016 | -0.000009 |
| depth_recur | 42 | 7 (50-350) | -0.000008 | -0.000005 |
| depth_recur | 7 | 7 (50-350) | -0.000005 | -0.000003 |

**Seed-averaged matched early training-loss deltas:**
- leaky_relu2: -0.013742 nats/token; equivalent scaling -0.008243 bpb (not measured validation).
- residual_center: -0.004832 nats/token; equivalent scaling -0.002899 bpb (not measured validation).
- stack: -0.017682 nats/token; equivalent scaling -0.010607 bpb (not measured validation).
- depth_recur: -0.000010 nats/token; equivalent scaling -0.000006 bpb (not measured validation).

The 2.405 bytes/token factor is taken from the prior first-2M-token validation metric as a unit conversion only.
This diagnostic cannot replace new final validation at identical 1350-step/5400s protocols.
In the original baseline seed 1337, step 350 had LR below 0.04, so that point is deliberately excluded.
