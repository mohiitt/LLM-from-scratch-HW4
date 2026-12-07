# HW4 — reviewer final evidence fixes (M4 Air, 16 GB)

For **corrected 1,350-step** final-stack weights ONLY. No training, no checkpoint changes, no original pilot/result mixing.

Professor's HW4: https://github.com/lkk688/DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/TUTORIAL_nanolm.md#hw-4--final-project--parameter-golf-on-a-laptop-parts-45

## Install in your existing HW4 folder

```bash
cd /Users/mohit/LLM-from-scratch-HW4
unzip -o ~/Downloads/HW4_Reviewer_Final_Fixes.zip -d .
export NANOLM_DIR=/Users/mohit/LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm
source "$NANOLM_DIR/.venv/bin/activate"
python scripts/hw4_final_fixes.py doctor
```

The doctor refuses source-hash drift and missing 1,350-step saved checkpoints. You must already have `HW4_Iteration_02_Tools.zip` installed, plus your local run checkpoints (`model.pt`), dataset and venv.

## Run full corrected-cohort compression/sliding checks (3 seeds sequentially)

```bash
cd /Users/mohit/LLM-from-scratch-HW4
nohup /usr/bin/caffeinate -i -s /bin/bash -c \
  'cd /Users/mohit/LLM-from-scratch-HW4 && export NANOLM_DIR=/Users/mohit/LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm && "$NANOLM_DIR/.venv/bin/python" scripts/hw4_final_fixes.py run' \
  > hw4_corrected_task4.log 2>&1 < /dev/null &
echo "Started PID=$!"
```

Screen lock (`Control+Command+Q`) is safe with the lid open, power connected. Do not train/evaluate in parallel on 16 GB. Actual runtime may exceed the reviewer's 30–45 minute estimate because the full 2M-token evaluation is repeated on 3 seeds for multiple quantizers.

Check in a second Terminal tab:

```bash
cd /Users/mohit/LLM-from-scratch-HW4
python scripts/hw4_final_fixes.py status
tail -n 30 hw4_corrected_task4.log
```

**What each completed seed produces:**

- `.../outputs/sweeps/hw4_corrective_1350_stack/stack_s<SEED>/compress.json` from the professor's actual `python -m nanolm.compress`.
- Grid: bits 8, 6, 4 × zlib, lzma, and float strides 0, 128.
- A **real corrected-stack** `int8+zlib` compressed binary, SHA-256, source hashes, 2M-token no-sliding bpb, and 2M-token quantized sliding@128 bpb; exact disk-file → decompressed state → model reload verified.
- `HW4_Iteration_02_Results/corrected_compression_review/dataset_manifest.json`: names, sizes, SHA-256 and train/val split.
- Updated bpb/size tables, cohort-specific leaderboard and a ready-to-review Markdown section.

**Technical scope:** `nanolm.compress` natively reports float sliding and each quantizer's no-sliding bpb. The companion `verify_quant_sliding.py` measures sliding on the *reloaded int8+zlib quantized artifact*. The script does **not** claim int6/int4 quantized sliding scores. It never mixes original pilot sliding scores into corrected results.

After the three seeds complete, package evidence:

```bash
python scripts/hw4_final_fixes.py report
python scripts/hw4_final_fixes.py package
```

Give your reviewer:
`HW4_Iteration_02_Results/corrected_compression_review/HW4_Corrected_Task4_Reviewer_Evidence.zip`

The package includes **all three real corrected int8+zlib binaries**, upstream grids, reload evidence, source snapshots, pytest log, data hashes, and corrected report section. It excludes giant training checkpoints; these remain on your Mac.

## Things to state honestly in the final report

1. Your 1,350-step (22.12M token) baseline is not a full 2,500-step (40.96M token) `L5_golf_mini` reproduction. It does satisfy the assignment's upper training budget.
2. Hardware throughput corrupted the original 30-minute pilot comparison; the new matched cohort repairs this.
3. LeakyReLU² improves on all three matched seeds; `residual_center` is a legitimate new-config, parameter-free null result, not an established improvement.
4. No evidence that the stack outperforms LeakyReLU² alone; three seeds do not establish exact additivity.
5. Depth recurrence's equal-step effect is unknown. The pilot feature choices used a confounded comparison. Model selection and leaderboard evaluation reuse validation data.
6. The **original** 1.672117 sliding bpb belongs only to the old seed-7 pilot. Use the corrected sliding scores from this kit for leaderboard comparisons.
7. Provide 3-seed paired deltas and optional exploratory t(2) intervals, not invalid old p-values.

## Higher-marks optional follow-up (separate from the required compression fixes)

The reviewer recommends a **three-seed full 2,500-step L5 baseline**. This costs additional GPU time and must be explicitly labeled as separate from the 1,350-step matched study. Train with the professor's unchanged `L5_golf_mini.yaml`, three seeds, `train.max_steps=2500`, `train.max_time_sec=5400`, same FineWeb shards. Do **not** pool the scores with 1,350-step arms. Reproduce full-budget stack only if budget/time permit; doing so doesn't replace the equal-step ablation study.

## After review

Use both the corrected architecture evidence ZIP and this new Task-4 evidence ZIP to draft the professor's 6–8 page report. No existing experiment has been rerun by packaging this script.

### Optional full L5 sweep — ready-to-run config

After the corrected Task 4 evidence is safely archived, this separate sweep tests all three seeds at the professor's full 2,500-step maximum, retaining the 5,400-second time cap. It reuses the original L5 config without new feature overrides. From the professor's NanoLM folder:

```bash
cd /Users/mohit/LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm
source .venv/bin/activate
python -m nanolm.sweep --sweep /Users/mohit/LLM-from-scratch-HW4/configs/hw4_full_l5_optional.yaml --dry-run
# After checking the plan, optional actual run (one job at a time):
nohup /usr/bin/caffeinate -i -s .venv/bin/python -m nanolm.sweep \
  --sweep /Users/mohit/LLM-from-scratch-HW4/configs/hw4_full_l5_optional.yaml \
  > /Users/mohit/LLM-from-scratch-HW4/hw4_optional_full_L5.log 2>&1 < /dev/null &
```

Do not treat a seed that stopped at 5,400 seconds before 2,500 steps as a full-budget reproduction. Preserve these measurements in a **separate** section; they are not matched controls for the 1,350-step ablations.
