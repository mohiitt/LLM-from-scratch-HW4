# HW4 corrective: residual_center

Experiment: 1350 steps, 5400 s maximum, MPS fp32, first 2,097,152 validation tokens, 3 seeds.
The learning-rate schedule differs from the previous 1800-second experiment; do not pool old and new outcomes.

| Seed | Status | Steps | Tokens | Train min | tok/s | Val bpb |
|---|---|---:|---:|---:|---:|---:|
| 1337 | complete_1350 | 1350 | 22118400 | 32.8 | 11239 | 1.723173 |
| 42 | complete_1350 | 1350 | 22118400 | 32.8 | 11247 | 1.719888 |
| 7 | complete_1350 | 1350 | 22118400 | 32.8 | 11245 | 1.724650 |

Completed full 1350-step seeds: 3/3.
**Mean +/- sample SD:** 1.722570 +/- 0.002438 bpb.

