# HW4 — Parameter Golf on Apple Silicon

Matched-budget architecture search and compression study for the professor’s [NanoLM Parameter Golf](https://github.com/lkk688/DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/TUTORIAL_nanolm.md#hw-4--final-project--parameter-golf-on-a-laptop-parts-45) assignment, run sequentially on an M4 MacBook Air (16 GB).

| | |
|---|---|
| **Platform** | Apple M4 · MPS · FP32 |
| **Seeds** | `1337`, `42`, `7` |
| **Validation** | First 2,097,152 tokens · no-sliding bpb (unless noted) |
| **Budget gate** | Compressed model + code ≤ **6.5 MB** |

---

## Research story

| Iteration | What happened | Where it lives |
|---|---|---|
| **1** | 30-minute pilot — wall-clock throughput confound discovered | `HW4_Iteration_01_*` |
| **2** | Matched **1,350-step** architecture comparison (valid study) | `HW4_Iteration_02_Results/` · `HW4_Iteration_02_Tools/` |
| **3** | Full **2,500-step** L5 baseline reproduction (separate cohort) | `…/optional_full_L5/` · `HW4_Iteration_03_Full_L5_Evidence.zip` |
| **4** | Corrected quantization grid + sliding-window verification | `…/corrected_compression_review/` |

> Iteration 3 scores are **not** matched controls for the Iteration 2 ablations. Keep them in a separate report section.

Naming map: [`docs/HW4_Iteration_Naming.md`](docs/HW4_Iteration_Naming.md)

---

## Results

All primary scores use the first **2,097,152** validation tokens. Unless noted, values are **no-sliding** bpb.

### Iteration 2 — matched 1,350-step architecture study

Protocol: 1,350 steps × 16,384 tokens/step = **22,118,400** train tokens · MPS FP32 · seeds 1337 / 42 / 7.

#### Summary

| Arm | Seeds done | Mean bpb | SD bpb | Mean Δ vs baseline |
|---|---:|---:|---:|---:|
| baseline | 3/3 | 1.722373 | 0.008777 | — |
| leaky_relu2 | 3/3 | 1.713399 | 0.003648 | **−0.008974** |
| residual_center | 3/3 | 1.722570 | 0.002438 | +0.000197 |
| stack (LeakyReLU² + residual_center) | 3/3 | 1.714013 | 0.001851 | −0.008360 |

#### Per-seed validation bpb

| Arm | seed 1337 | seed 42 | seed 7 |
|---|---:|---:|---:|
| baseline | 1.716884 | 1.717739 | 1.732496 |
| leaky_relu2 | 1.710585 | 1.712093 | 1.717520 |
| residual_center | 1.723173 | 1.719888 | 1.724650 |
| stack | 1.711913 | 1.714718 | 1.715409 |

#### Paired deltas vs matched baseline (negative = better)

| Arm | Δ s1337 | Δ s42 | Δ s7 | Mean Δ |
|---|---:|---:|---:|---:|
| leaky_relu2 | −0.006299 | −0.005646 | −0.014976 | **−0.008974** |
| residual_center | +0.006289 | +0.002148 | −0.007846 | +0.000197 |
| stack | −0.004971 | −0.003021 | −0.017087 | −0.008360 |

#### Leave-one-out inside the stack

| Removed feature | Mean (stack − LOO) bpb | Reading |
|---|---:|---|
| leaky_relu2 | −0.008557 | Removing LeakyReLU² hurts (it carries the gain) |
| residual_center | +0.000614 | Removing residual_center is ~neutral |

**Takeaways:** LeakyReLU² improves all three matched seeds. `residual_center` is a valid null/mixed result. The final stack is essentially tied with LeakyReLU² alone.

Source: [`HW4_Iteration_02_Results/analysis/matched_comparison.md`](HW4_Iteration_02_Results/analysis/matched_comparison.md)

---

### Iteration 3 — full L5 baseline (2,500 steps)

Separate cohort from Iteration 2. Professor L5 config · `train.max_steps=2500` · `train.max_time_sec=5400` · all three seeds reached **full 2,500 steps** (40,960,000 tokens).

| Seed | Steps | val_bpb (no sliding) |
|---:|---:|---:|
| 1337 | 2500 | **1.633652** |
| 42 | 2500 | **1.635395** |
| 7 | 2500 | **1.639561** |
| **Mean** | | **≈ 1.6362** |

Paths: `HW4_Iteration_02_Results/optional_full_L5/sweeps/hw4_optional_full_l5_2500/`

---

### Iteration 4 — corrected compression & sliding (final stack)

Grid from `nanolm.compress` on the three matched stack checkpoints; int8+zlib binaries verified with round-trip reload + 2M-token scoring.

#### Quantization / compressor grid (mean ± sample SD)

| Bits | Compressor | Quant bpb | Quant cost (bpb) | Worst model+code MB | Fits 6.5 MB? |
|---:|---|---:|---:|---:|:---:|
| 8 | zlib | 1.714071 ± 0.001846 | +0.000058 | 6.107 | Yes |
| 8 | lzma | 1.714071 ± 0.001846 | +0.000058 | 6.116 | Yes |
| 6 | zlib | 1.715194 ± 0.001889 | +0.001180 | 4.637 | Yes |
| 6 | lzma | 1.715194 ± 0.001889 | +0.001180 | 4.497 | Yes |
| 4 | zlib | 1.736019 ± 0.000644 | +0.022005 | 3.249 | Yes |
| 4 | lzma | 1.736019 ± 0.000644 | +0.022005 | 3.031 | Yes |

#### Verified int8 + zlib artifacts (corrected stack)

| Seed | Float no-slide | Float slide@128 | Quant no-slide | Quant slide@128 | Artifact MB |
|---:|---:|---:|---:|---:|---:|
| 1337 | 1.711913 | 1.666800 | 1.711974 | 1.666861 | 6.107 |
| 42 | 1.714718 | 1.670252 | 1.714787 | 1.670339 | 6.104 |
| 7 | 1.715409 | 1.671189 | 1.715452 | 1.671230 | 6.107 |

**Leaderboard (corrected cohort, int8+zlib):**  
no-sliding **1.714071 ± 0.001846** bpb · sliding@128 **1.669477 ± 0.002309** bpb · worst artifact **6.107 MB** (under 6.5 MB).

Source: [`HW4_Iteration_02_Results/corrected_compression_review/HW4_Task4_Corrected_Results.md`](HW4_Iteration_02_Results/corrected_compression_review/HW4_Task4_Corrected_Results.md)

---

## Repository layout

```text
LLM-from-scratch-HW4/
├── configs/                  # Sweep configs (incl. optional full L5)
├── scripts/                  # Training, corrective, Task-4 tooling
├── tests/                    # Offline / kit correctness tests
├── docs/                     # Design notes, checklists, naming map
├── analysis/                 # Pilot-stage plots & summaries
├── report/                   # Working Markdown report + sections
├── outputs/                  # Lightweight pilot metrics (no weights)
├── HW4_Iteration_02_Tools/   # Corrective experiment tooling
├── HW4_Iteration_02_Results/ # Matched runs, full L5, compression study
├── PACKAGE_MANIFEST.json
└── requirements-analysis.txt
```

### Important result paths

| Path | Contents |
|---|---|
| `HW4_Iteration_02_Results/outputs/sweeps/` | Matched 1,350-step arms |
| `HW4_Iteration_02_Results/optional_full_L5/` | Full 2,500-step L5 baselines |
| `HW4_Iteration_02_Results/corrected_compression_review/` | Task 4 tables & leaderboard |
| `HW4_Iteration_02_Results/sweeps/stack.yaml` | Final-stack sweep config |
| `configs/hw4_full_l5_optional.yaml` | Optional full-budget L5 config |

---

## What’s in Git vs kept local

| Commit to GitHub | Keep local / submit separately |
|---|---|
| Configs, scripts, tests, docs, report | `*.pt` / `*.bin` checkpoints |
| Metrics, configs, curves (`.json` `.yaml` `.csv` `.md` `.jsonl` `.png`) | Evidence ZIPs (`*.zip`) |
| Provenance manifests & source hashes | Dataset shards / tokenizer dumps |
| Analysis summaries | Runtime `*.log` / `*.pid` / `*.nohup` |

Local evidence archives (not in Git):

- `HW4_Iteration_02_Results/corrected_compression_review/HW4_Corrected_Task4_Reviewer_Evidence.zip`
- `HW4_Iteration_03_Full_L5_Evidence.zip`
- `HW4_Iteration_02_Results/HW4_Reviewer_Corrective_Evidence.zip`

---

## Environment

```bash
cd ~/LLM-from-scratch-HW4
export NANOLM_DIR=~/LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm
source "$NANOLM_DIR/.venv/bin/activate"
```

Primary upstream config: `nanolm/configs/laptop/L5_golf_mini.yaml`  
Hard constraints observed: **≤ 5,400 s / run**, **≤ 2,500 steps**, sequential jobs only on 16 GB.

---

## Reproducing highlights

### Matched corrective study (already completed)

```bash
python scripts/hw4_corrective.py status
python scripts/hw4_corrective.py analyze
```

### Corrected compression / sliding study (already completed)

```bash
python scripts/hw4_final_fixes.py doctor
python scripts/hw4_final_fixes.py status
python scripts/hw4_final_fixes.py report
```

### Optional full L5 baseline

```bash
python -m nanolm.sweep --sweep configs/hw4_full_l5_optional.yaml --dry-run
# then run without --dry-run, one job at a time
```

See also: [`docs/HW4_Final_Fixes_README.md`](docs/HW4_Final_Fixes_README.md) · [`docs/HW4_M4_Corrections_README.md`](docs/HW4_M4_Corrections_README.md)

---

## Integrity notes

1. **Equal-step comparison** repairs the pilot’s variable token throughput under a wall-clock cap.
2. Ablations change **one** technique from L5; `residual_center` is a real typed switch with causality tests.
3. Final validation uses the first **2,097,152** tokens; do not mix float / sliding / quantized scores without labeling the protocol.
4. Three seeds are exploratory — report paired deltas, not overclaimed significance.
5. Quantized sliding bpb is measured **after** decoding on-disk compressed bytes and reloading weights.

---

## Report & docs

| Document | Role |
|---|---|
| [`report/HW4_Working_Report.md`](report/HW4_Working_Report.md) | Cumulative working report |
| [`docs/RESEARCH_DESIGN.md`](docs/RESEARCH_DESIGN.md) | Experimental design |
| [`docs/REVIEWER_VERIFICATION_CHECKLIST.md`](docs/REVIEWER_VERIFICATION_CHECKLIST.md) | Reviewer checklist |
| [`docs/HW4_Iteration_Naming.md`](docs/HW4_Iteration_Naming.md) | Folder / ZIP rename map |

---

## License / attribution

Course work for SJSU CMPE / DeepDataMiningLearning NanoLM HW4.  
Upstream tutorial and NanoLM reference remain the professor’s repository linked above.
