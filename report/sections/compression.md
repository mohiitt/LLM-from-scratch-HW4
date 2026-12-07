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
