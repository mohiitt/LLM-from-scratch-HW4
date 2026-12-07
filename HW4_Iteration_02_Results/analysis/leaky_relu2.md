# HW4 corrective: leaky_relu2

Experiment: 1350 steps, 5400 s maximum, MPS fp32, first 2,097,152 validation tokens, 3 seeds.
The learning-rate schedule differs from the previous 1800-second experiment; do not pool old and new outcomes.

| Seed | Status | Steps | Tokens | Train min | tok/s | Val bpb |
|---|---|---:|---:|---:|---:|---:|
| 1337 | complete_1350 | 1350 | 22118400 | 32.7 | 11287 | 1.710585 |
| 42 | complete_1350 | 1350 | 22118400 | 32.6 | 11293 | 1.712093 |
| 7 | complete_1350 | 1350 | 22118400 | 32.6 | 11296 | 1.717520 |

Completed full 1350-step seeds: 3/3.
**Mean +/- sample SD:** 1.713399 +/- 0.003648 bpb.

