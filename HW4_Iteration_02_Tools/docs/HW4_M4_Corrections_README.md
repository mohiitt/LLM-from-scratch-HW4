# HW4 reviewer corrective study - Mac M4 Air / 16 GB

**Use this as an add-on, not a replacement for the HW4 kit.** Extract these files into
`/Users/mohit/LLM-from-scratch-HW4`. They create ONLY
`/Users/mohit/LLM-from-scratch-HW4/HW4_Iteration_02_Results/` as their output root.
The existing original experiment results, professor source patch, and checkpoints are **not** modified.

Professor's assignment: https://github.com/lkk688/DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/TUTORIAL_nanolm.md#hw-4--final-project--parameter-golf-on-a-laptop-parts-45

## Key protocol correction

The NanoLM trainer uses `progress=max(step/max_steps, train_elapsed/max_time_sec)`
for WSD LR decay. Therefore, **only** rerunning the baseline with
`max_steps=1350,max_time_sec=5400`, then directly comparing it with your previous
`max_steps=2500,max_time_sec=1800` stack, would still be confounded by LR schedule.

The code provides five separate same-protocol arms (each three seeds):

- `baseline`: unchanged L5 model (3 seeds)
- `leaky_relu2`: activation change only (3 seeds)
- `residual_center`: original new feature only (3 seeds)
- `stack`: leaky_relu2 plus residual_center (3 seeds)
- `depth_recur`: optional third technique (3 seeds)

ALL new runs use 1350 steps, at most 5400 seconds per run,
16,384 tokens/step, identical FineWeb train/validation, fp32/MPS,
final first 2,097,152 validation tokens, no sliding.
1350 steps = 22,118,400 tokens, less than the official L5 40,960,000 ceiling.
A slow run may reach the **time cap before 1350 steps**; the script prominently marks
`time_capped_early`, excludes it from matched-step statistics, and will NOT claim
that all comparisons are controlled.

These are **1350-step corrective runs** and must not be mislabeled as reproductions
of the full 2500-step L5 reference. No p-values or additive claims from the earlier
confounded 1800-second experiments are reused.

## Setup (once)

Open Terminal on your M4, with the power adapter connected and lid open:

```bash
cd /Users/mohit/LLM-from-scratch-HW4
unzip -o ~/Downloads/HW4_Iteration_02_Tools.zip -d .
export NANOLM_DIR=/Users/mohit/LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm
source "$NANOLM_DIR/.venv/bin/activate"
python scripts/hw4_corrective.py prepare
python scripts/hw4_corrective.py test
python scripts/hw4_corrective.py run baseline --dry-run
```

If the original feature patch isn't installed, STOP: use your existing HW4 kit
`python scripts/hw4.py feature-install`, then rerun `prepare` and `test`.
The `test` command saves actual pytest output and copies model-defining code with hashes.

To check machine throughput before committing to long runs, from the professor folder:

```bash
cd "$NANOLM_DIR"
python -m nanolm.bench -c nanolm/configs/laptop/L5_golf_mini.yaml
cd /Users/mohit/LLM-from-scratch-HW4
```

The official 5400s cap implies **at least about 4,100 tokens/s** to reach 1350 steps,
with practical margin needed for throughput fluctuations. If your baseline cannot
reach all 1350 steps, the results will be labeled as non-matched.

## Choose how to run

**Option A - minimally correct the most important reviewer concern first:**

```bash
python scripts/hw4_corrective.py run baseline
python scripts/hw4_corrective.py run leaky_relu2
python scripts/hw4_corrective.py analyze
```

This gives a proper newly matched baseline-vs-LeakyReLU2 comparison *if all six
seeds reach 1350*. It does not yet establish final stack additivity.

**Option B - run a complete new matched architecture comparison:**

```bash
python scripts/hw4_corrective.py run residual_center
python scripts/hw4_corrective.py run stack
python scripts/hw4_corrective.py analyze
```

Run after Option A. This establishes matched baseline, both isolated features,
final stack, and two leave-one-out contrasts from the same 1350-step protocol.

**Option C - run the whole first-four-arm study unattended, leaving your screen locked:**

```bash
cd /Users/mohit/LLM-from-scratch-HW4
export NANOLM_DIR=/Users/mohit/LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm
nohup /usr/bin/caffeinate -i -s /bin/bash scripts/hw4_mac_overnight.sh full \
  > hw4_corrective_overnight.log 2>&1 < /dev/null &
echo "PID=$!"
```

For *only* baseline and LeakyReLU2 initially, use `essential` instead of `full`.
`full` reuses already finished seeds if you run it after `essential`.
Only one stage/seed executes at a time; no concurrent MPS loads.

**Lock the Mac screen:** press `Control + Command + Q`. Keep the **lid open** and
**power adapter connected**. `caffeinate -i -s` prevents idle system sleep while the
process is alive, including with the screen locked; it does not permit reliable
training with the lid closed or protect against shutdown/power loss.

## Check progress

In another Terminal tab (without starting another training process):

```bash
cd /Users/mohit/LLM-from-scratch-HW4
source /Users/mohit/LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm/.venv/bin/activate
python scripts/hw4_corrective.py status
cat HW4_Iteration_02_Results/heartbeat.json
tail -n 35 hw4_corrective_overnight.log
```

Saved after each completed seed:

- `HW4_Iteration_02_Results/analysis/<arm>.md`
- `HW4_Iteration_02_Results/analysis/run_status.csv`
- `HW4_Iteration_02_Results/analysis/matched_comparison.md`
- `HW4_Iteration_02_Results/HW4_Reviewer_Corrective_Evidence.zip`
- `HW4_Iteration_02_Results/provenance/pytest_feature.log`
- `HW4_Iteration_02_Results/provenance/source_snapshot.json` and copies of source
- upstream complete run folders at `HW4_Iteration_02_Results/outputs/sweeps/...`

The old `outputs/sweeps/...` is left intact. If a process is interrupted **during**
a seed, NanoLM doesn't resume the weights mid-run. Do not delete `CLAIM`
files or automatically overwrite a half-finished seed; verify no process is running
first, then move the incomplete run directory aside manually and repeat the command.
Finished seeds are skipped when restarting.

## Compression: actual int8+zlib blob, decode, sliding-window bpb

Before compression, generate the zero-GPU step-matched train-loss analysis from the
original local logs (the package also includes a snapshot based on your uploaded archive):

```bash
python scripts/early_training_analysis.py
```

The original compression JSON only contains sizes and no actual compressed binary.
To generate a real blob from the **original saved stack seed 7**, independently
reload bytes, and evaluate non-sliding + stride-128 over the first 2M validation tokens:

```bash
cd /Users/mohit/LLM-from-scratch-HW4
/usr/bin/caffeinate -i -s "$NANOLM_DIR/.venv/bin/python" \
  scripts/verify_quant_sliding.py --source original --seed 7 --bits 8 \
  --compressor zlib --stride 128
```

The same command with `--source corrective` uses your **new** 1350-step stack
once that particular seed has completed. For int6 repeat with `--bits 6`.
The script writes the real `.bin`, SHA-256, source file hashes and size, and a JSON
report under `HW4_Iteration_02_Results/artifacts/` without changing upstream
`compress.json` or other evidence. It verifies **the bytes from disk**, loads the
decompressed weights, and runs both evaluations. The score after decoding is the
quantized model's sliding bpb; it is *not* proof that the .bin is itself a runnable
standalone program. Note that sliding-window evaluation adds substantial GPU work.

To include the actual blob for the reviewer (the ZIP becomes larger):

```bash
python scripts/hw4_corrective.py pack --with-artifact
```

## Reviewer handoff

Send the generated `HW4_Reviewer_Corrective_Evidence.zip` **alongside** your old
`HW4_All_Research_Evidence.zip`, to distinguish the original confounded experiment
from corrected comparisons. Include the `.bin` if submitting the byte-size proof.

The reports are descriptive and do not claim that a time-capped early run is
matched or that three seeds settle statistical uncertainty. The new report's final
leaderboard must specify exactly which model, dataset window, step cap, quantizer,
compressor and evaluation stride were used.

## Stop conditions

Do not run other GPU-heavy processes on the M4 while training. Check for hardware
thermal throttling, unusually low tokens/s, data missing, tests failing, or time
cap running out before 1350 steps. If baseline stays below ~4100 tokens/s the
fixed-step protocol may be impossible within 5400 seconds; report this openly.

To include depth recurrence later:

```bash
python scripts/hw4_corrective.py run depth_recur
```

Each new run remains within the stated laptop/L5 budget. Source code isn't
committed automatically; commit the existing feature patch and record its revision
when preparing the final submission.
