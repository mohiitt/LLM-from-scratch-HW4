# HW4 Parameter Golf: staged 16 GB Mac research kit

**Purpose.** Execute the professor's [HW4 Parameter Golf](https://github.com/lkk688/DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/TUTORIAL_nanolm.md#hw-4--final-project--parameter-golf-on-a-laptop-parts-45) **one stage at a time**, with three matched seeds, documented independent ablations, a genuinely new causal architecture switch, a chosen combined stack, leave-one-out validation, and a 6.5 MB model+code export audit.

This is a **starter kit**: no results have been fabricated, pretrained weights are not included, and no stage has been run on your machine. The scripts were built against the upstream NanoLM source interfaces as inspected on December 5, 2026. The professor may update the code; the installer fails on changed anchors rather than guessing. Your coding agent should validate the source against your actual checkout before training.

## Critical deadline and 16 GB warning

Official `L5_golf_mini.yaml`: up to 2,500 steps × 16,384 tokens = 40,960,000 tokens, **training time cap 5,400 seconds per run**. A full 15-run minimal plan can exceed **22.5 hours of training cap alone**, plus final evaluation and compression. On your M4 Air, *do not start 3 seeds concurrently*. The laptop reference reports MPS/fp32 baseline around 1.8 GB memory; background load and Metal overhead still matter.

**Deadline mode example:** `--cap-sec 1800` applies an identical 30-minute training cap to every model/seed. This respects the **maximum** assignment budget, but is a **short-budget study, not reproduction of the full L5 reference score**. The report automatically labels this limitation. You may select any cap ≤5400 seconds **before training starts**, including the full 5400 if feasible.

Before any run, use the upstream 13-step `nanolm.bench` to estimate MPS memory and elapsed time on *this* Mac. Keep lid open and charger connected. Prefer CPU-safe diagnosis to simultaneous GPU jobs.

## Installation (once)

Download and unzip `HW4_Parameter_Golf_Research_Kit.zip` into `/Users/mohit/LLM-from-scratch-HW4`.

```bash
cd /Users/mohit/LLM-from-scratch-HW4
export NANOLM_DIR=/Users/mohit/LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm
source "$NANOLM_DIR/.venv/bin/activate"
python scripts/hw4.py init --cap-sec 1800
python scripts/hw4.py doctor
python scripts/hw4.py feature-install
python scripts/hw4.py bench
python scripts/hw4.py plan
```

**The feature-install command intentionally modifies the professor checkout** `nanolm/config.py`, `nanolm/models/gpt.py`, and `nanolm/tests/test_nanolm.py`, with `.hw4_original.bak` backups, adding `model.residual_center` (default `False`) and a causality/feature-effect test. It will stop and report an anchor mismatch if the upstream source is incompatible. Do not proceed if the tests fail. The code is provided in `scripts/install_original_feature.py` for audit before installation.

## Agent-driven task-by-task workflow

| Stage | Command | Required checks / auto-generated outputs |
|---|---|---|
| Task 1: baseline | `python scripts/hw4.py run baseline` | 3 seed runs. Validated token/time budgets. Analysis CSV, plots, `report/sections/baseline.md`, reviewer ZIP. |
| Task 2: ablation | `python scripts/hw4.py run ablation` | 3 techniques × 3 seeds, isolated from L5. Same settings; per-seed deltas and paired p-values. |
| Choose stack | `python scripts/hw4.py select leaky_relu2 depth_recur` | Only after **reviewing** Task 2; choose whichever actually helps. New feature may legitimately be a negative result. |
| Task 3: stack | `python scripts/hw4.py run stack` | 3 matched seeds, checks whether isolated gains add. |
| Task 3: leave-one-out | `python scripts/hw4.py run loo` | With ≤2 selected features, reuses exactly identical already-trained 3-seed single arms (no extra compute); with 3, trains each leave-one-out separately. |
| Task 4: bytes | `python scripts/hw4.py run compression` | Int8/int6/int4 × zlib/lzma, evaluated on 2M tokens; includes actual code bytes and a 6.5 MB eligibility gate; leaderboard CSV. |

Each stage **ends automatically after its own analysis**. The script **never moves to the next stage**, so a person/LLM agent can inspect the results and decide what to do next. A failed/interrupted stage can be retried with the **exact same command**: upstream NanoLM skips completed `metrics.json` runs. The launcher reclaims orphan claim files only while holding a project-wide single-run lock.

At any time:

```bash
python scripts/hw4.py status
python scripts/hw4.py analyze baseline  # re-analyze a fully completed stage, no training
python scripts/hw4.py report            # regenerate cumulative report from completed sections
```

The Python supervisor writes a heartbeat file `checkpoints/active.json` roughly every **20 seconds**, prints a detailed progress checkpoint every **2 hours** while running, and records a completion checkpoint after each stage. `status` reads it; your external LLM agent can inspect at its own cadence. **This package does not autonomously message an LLM, schedule a remote check, or continue work without the agent running locally.**

After every completed stage, upload the appropriate `handoff/HW4_<stage>_Evidence.zip` to the reviewer. It contains small metrics, logs, configs, source patch files, and growing Markdown report sections; **never checkpoints or dataset shards**.

## Core experimental integrity gates

1. Fixed 3 seeds: `[1337, 42, 7]`; same fixed training cap and final 2,097,152 validation tokens; final numerical comparisons use same no-sliding bpb.
2. Each ablation changes **only one** technique from L5. The new `residual_center` is implemented as a typed config key with an explicit causality and switch-effect test (not merely a YAML value ignored by code).
3. Every finished run must have `metrics.json`, `config.yaml`, `meta.json`, `model.pt` (local), valid bpb, and the token/time/evaluation limits. Data training and validation shards must be distinct.
4. Runtime/FLOPs: record actual time and token counts. Compute is **estimated** `6 × total parameters × tokens`, not measured hardware FLOPs; depth recurrence changes actual operations and may make this approximation optimistic.
5. Eligible artifacts must satisfy `compressed_model_bytes + source_code_bytes ≤ 6,500,000` **for all three seeds** at the selected quantization/compressor setting.
6. Do not confuse float32/sliding validation with compressed/int6/non-sliding bpb. Report the actual evaluation variant used for any leaderboard number.
7. Paired p-values from `nanolm.analyze` are supplied, but three seeds yield fragile tests (df=2). Prefer same-seed deltas and the ~2× seed-noise criterion, and discuss negative results and potential bugs.

## Report structure

The growing file `report/HW4_Working_Report.md` has the assignment's sections (question and hypothesis; setup; results; analysis; conclusion/limitations), a placeholder for the required *what we learned unexpectedly* paragraph, and linked figures. Each completed task replaces the corresponding placeholder with evidence and produces a stage ZIP. **Do not present this raw cumulative Markdown as a polished final report**: the final submission requires 6–8 pages plus a leaderboard row, review of all figures, and a fully written learning paragraph. A final Word/PDF layout can be generated after all stages without changing raw experiments.

## If interrupted

- Interrupt the foreground launcher with `Ctrl-C` once; its process group is signaled and finished runs remain.
- Restart with **the same stage command**; prior completed seeds are reused.
- If the terminal closed unexpectedly, inspect `pgrep -fl 'nanolm.sweep|nanolm.train|hw4.py'` before restarting. Do not start parallel jobs or manually delete active claim files.
- Inspect `checkpoints/active.json`, `logs/<stage>.log`, and `outputs/sweeps/<sweep>/<arm>_s<seed>/stdout.log` if a job failed.
- Always run `status` after an interruption; only continue on a complete valid 3-seed stage.

## Deliverables for GitHub

Submit `configs/`, `scripts/`, `analysis/`, `report/`, `checkpoints/` (redact host information as needed), and the final leaderboard. Keep `model.pt`, model.int files, tokenizer/data shards, `.venv`, huge caches and snapshots **off GitHub**. Commit the modified upstream feature source/test to an appropriate fork or provide the feature patch and source hashes; do not pretend the post-hoc commit was the exact training-time Git state.
