# Instructions to the execution/reviewer LLM agent

You are running the HW4 Parameter Golf study on an **Apple M4 MacBook Air with only 16 GB unified memory**. Your task is to execute **ONE stage at a time**, review outputs, and produce incremental report analysis. The student must submit by Monday December 7, 2026 at 23:59 Pacific.

## Operating rules (strict)

- Do **not** run multiple model training/compression processes simultaneously. Do **not** silently increase budget beyond `L5` max of 40.96M tokens or 5400 seconds. If deadline cap 1800 is chosen, keep it equal for every variant and clearly disclose shortening.
- Run `doctor`, `feature-install` and causality unit tests before training feature ablations. Inspect the patch itself; it changes the professor's source with backups. Never proceed if patch/test validation fails.
- Start with a **13-step benchmark** for a measured memory/time forecast. Do not assume the professor's NVIDIA timings apply to this Mac.
- Every 2 hours of local run time, inspect `python scripts/hw4.py status`, `checkpoints/active.json`, logs, free RAM and swap. The runner writes local heartbeats automatically; this external agent must be actually running to inspect them.
- If a stage finishes, the runner creates `analysis/<stage>/`, `report/sections/<stage>.md`, updates `report/HW4_Working_Report.md`, and writes `handoff/HW4_<stage>_Evidence.zip` automatically. **Review the report section immediately before moving to the next stage.** No training may be started if a gate failed.
- If a job crashes or `metrics.json` is absent, identify the root cause. Do not count partial logs as completed experiments or overwrite a completed seed. Resume only after confirming no other training process is alive.
- Treat compressed size as `model_bytes + code_bytes` in **decimal** MB. Inspect `fits_budget` for each seed and compression grid; ignore attractive bpb if artifact fails 6.5 MB.
- Do not conclude small 3-seed deltas are significant solely from t-tests. Report paired per-seed deltas, SD, noise floor, time, sampled tokens, and FLOP estimate; flag underpowered findings.
- If 3-isolated-technique results are mixed, choose **at most two** techniques for the final stack unless the evidence clearly justifies a third and time remains. If exactly two, the leave-one-out conditions equal already-run single-feature ablations and can be reused without rerunning.
- Keep the use of validation data restricted to model evaluation and selection only. Never feed validation samples into `train_batch`, tuning data, or new model training.

## One-time setup

```bash
cd /Users/mohit/LLM-from-scratch-HW4
export NANOLM_DIR=/Users/mohit/LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm
source "$NANOLM_DIR/.venv/bin/activate"
python scripts/hw4.py init --cap-sec 1800
python scripts/hw4.py doctor
python scripts/hw4.py feature-install
python scripts/hw4.py bench
```

The chosen cap is a budget decision. If the student prefers the full reference cap, **before runs exist**, use `--cap-sec 5400` instead. The official 5400s cap can multiply total runtime considerably.

## Stage sequence (stop for approval after each)

```bash
python scripts/hw4.py run baseline
# Review evidence and analysis, then
python scripts/hw4.py run ablation
# Choose features based on paired outcomes, not memory of tutorial results:
python scripts/hw4.py select leaky_relu2 depth_recur
python scripts/hw4.py run stack
python scripts/hw4.py run loo
python scripts/hw4.py run compression
```

After final stage, review `analysis/compression/leaderboard.csv` and `report/HW4_Working_Report.md`. Prepare a 6–8-page final report **only from actual completed logs and evaluated figures**. Do not fabricate training curves, p-values, compression costs, or model-size eligibility.

## After every stage, report to the student

- Number of complete and failed seeds; elapsed wall-clock / recorded training minutes per run; min/avg/max MPS peak memory.
- Per-configuration mean ± sample SD bpb; exact same-seed differences; paired p-values; 2× noise-floor threshold.
- Plot titles and paths, with axes and units verified.
- Artifact size eligibility and compression/quantization gap when available.
- Any failed causality test, changed code/config, missing file, or budget protocol deviation.
- Link or path to the incremental reviewer evidence ZIP. Ask for explicit go-ahead only when a next-stage feature choice is needed; never rerun identical experiments without a reason.
