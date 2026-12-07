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

## Key findings (Iteration 2)

| Arm | Mean val bpb (3 seeds) | vs matched baseline |
|---|---:|---:|
| Baseline | 1.7224 | — |
| LeakyReLU² | 1.7134 | **−0.0090** (improves all seeds) |
| `residual_center` | 1.7226 | ~0 (null / mixed) |
| Final stack | 1.7140 | −0.0084 (≈ LeakyReLU² alone) |

**Full L5 baseline** (Iteration 3, 2,500 steps): seeds ≈ **1.634 / 1.635 / 1.640** bpb.

Details: [`HW4_Iteration_02_Results/analysis/matched_comparison.md`](HW4_Iteration_02_Results/analysis/matched_comparison.md)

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
