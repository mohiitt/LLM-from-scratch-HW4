# HW4 Task 4 — corrected 1,350-step final stack

**Cohort:** 1,350 steps × 16,384 train tokens per step; seeds 1337, 42, 7; M4 MPS fp32.
**Validation:** first 2,097,152 tokens, 512-token sequence, identical shards and scorer.
**Provenance:** generated from saved corrected model.pt checkpoints only; original 30-minute cohort excluded.

## Full quantization/compressor grid

| Bits | Compressor | Quant bpb (mean ± sample SD) | Mean quantization cost (bpb) | Worst model + code MB | Fits 6.5 MB? |
|---:|---|---:|---:|---:|:---:|
| 8 | zlib | 1.714071 ± 0.001846 | +0.000058 | 6.107372 | Yes |
| 8 | lzma | 1.714071 ± 0.001846 | +0.000058 | 6.116246 | Yes |
| 6 | zlib | 1.715194 ± 0.001889 | +0.001180 | 4.637490 | Yes |
| 6 | lzma | 1.715194 ± 0.001889 | +0.001180 | 4.496722 | Yes |
| 4 | zlib | 1.736019 ± 0.000644 | +0.022005 | 3.249089 | Yes |
| 4 | lzma | 1.736019 ± 0.000644 | +0.022005 | 3.031222 | Yes |

Lossless compressors cannot change bpb for the *same* dequantized weights; they can change bytes. The upstream `nanolm.compress` command computes the grid by reloading quantized weights before no-sliding scoring.

**Conservative code-size check:** counting every Python source in the tested source manifest (89,335 bytes, rather than only model and quantization code), the worst int8+zlib artifact is 6.174969 MB.

## Sliding evaluation — verified int8+zlib binaries

| Seed | Float no sliding | Float sliding @128 | Quantized no sliding | Quantized sliding @128 | Blob bytes | SHA-256 prefix |
|---:|---:|---:|---:|---:|---:|---|
| 1337 | 1.711913 | 1.666800 | 1.711974 | 1.666861 | 6,085,550 | `d6da5bdf9ad3282d` |
| 42 | 1.714718 | 1.670252 | 1.714787 | 1.670339 | 6,082,095 | `2f24497f25701d08` |
| 7 | 1.715409 | 1.671189 | 1.715452 | 1.671230 | 6,085,634 | `c7dd8d1fe59c8830` |

**Corrected-cohort leaderboard, no sliding:** 1.714071 ± 0.001846 bpb, largest model+code 6.107372 decimal MB, `HW4_Reviewer_Corrections/sweeps/stack.yaml`.
**Corrected-cohort leaderboard, sliding@128 (int8+zlib):** 1.669477 ± 0.002309 bpb; same quantized model blobs.

## Study interpretation and limitations

- The corrected equal-step architecture comparison is the valid study; the original 30-minute pilot was confounded by variable token throughput.
- LeakyReLU² improved all three matched seeds; `residual_center` returned a null/mixed-sign result.
- Both pilot feature choice and corrected model selection inspected this validation set; do not describe the final leaderboard score as an untouched test set.
- Depth recurrence was evaluated only in the confounded pilot, not within this matched cohort; do not assert it was inferior.
- The original 30-minute seed-7 1.672117 sliding result belongs only to the pilot and must not be used as the corrected score.
- The 1,350-step baseline stays within L5 maximum compute but is **not** a full 2,500-step L5 reproduction.
- Quantized sliding bpb is measured *after decoding exact on-disk compressed bytes* and reloading into NanoLM; it is not measured directly on an entropy-coded bitstream.
- Three seeds are exploratory; avoid unsupported claims of statistical significance.

## Reproduction commands

```bash
# From /Users/mohit/LLM-from-scratch-HW4 with the pre-existing NanoLM .venv activated
python scripts/hw4_final_fixes.py doctor
python scripts/hw4_final_fixes.py run
python scripts/hw4_final_fixes.py report
python scripts/hw4_final_fixes.py package
```

## Matched architecture comparison

See `HW4_Reviewer_Corrections/analysis/matched_comparison.md` for baseline, LeakyReLU², residual_center and stack paired differences.
