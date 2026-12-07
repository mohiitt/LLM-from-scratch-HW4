# Reviewer verification checklist — mandatory gate after EACH stage

The main lesson from HW3 is that completion is not the same thing as correctness. Mark each item PASS / FAIL / NOT YET TESTED from the evidence, not from the script's promises.

## Run integrity

- [ ] Exact upstream source commit recorded in `meta.json`; dirty/modified source status disclosed; config defaults resolved.
- [ ] 3 seed IDs are **1337, 42, 7** for every arm and final stack; all seeds have success metrics and actual checkpoint.
- [ ] `train.max_steps` ≤ 2500, `tokens_seen` ≤ 40,960,000, `train_time_sec` ≤ 5400 (+ stopping overhead), and the SAME chosen max-time cap across arms.
- [ ] Report actual tokens processed and actual training wall-clock time per seed; time-capped runs did not process the same tokens necessarily.
- [ ] One MPS training/compression process at a time; review `peak_mem_mb` and macOS swap where available.
- [ ] `eval.final_eval_tokens = 2097152`, the official first validation window; periodic eval length different and labeled.
- [ ] The training `*_train_*.bin` files and validation `*_val_*.bin` files are disjoint; no validation data was used in optimization or any learned adapter.

## Novelty, controls and statistics

- [ ] `residual_center` exists in both `ModelConfig` and `models/gpt.py`, is OFF by default, and changes logits when enabled.
- [ ] `nanolm/tests/test_nanolm.py` tests causality and the feature's effect, and tests ran successfully before starting the novel ablation.
- [ ] Each ablation's `model.*` changes **exactly** the declared isolated feature(s); no LR/optimizer/schedule/data-budget confounds.
- [ ] Per-arm mean bpb, sample SD, every per-seed delta, paired p-value, and sample counts are reported (df=2).
- [ ] Improvements below ~2× seed noise are 'not resolved' rather than 'better'; unusually unstable or failed runs described.
- [ ] Curves show validation bpb vs sampled train tokens in millions; final-result plots have seed points/SD bars, proper axis units and captions.

## Stack and leave-one-out

- [ ] Features chosen based on completed 3-seed ablations; candidate negative results retained and discussed.
- [ ] Final stack uses exactly the chosen source feature values and the baseline-controlled budget.
- [ ] Additivity predicted improvement is compared to the actual three-seed stack mean; no unmeasured synergy claims.
- [ ] Every leave-one-out configuration is actually tested for 3 seeds or demonstrably identical to a previously tested isolated arm (2-feature stack reuse), with seed/time/eval match.

## Compression and leaderboard

- [ ] `nanolm.compress` ran on the **trained final stack checkpoint for each of 3 seeds**, on the official 2M validation tokens.
- [ ] Both `zlib` and `lzma` tested at int8, int6 and int4; round-trip bpb and delta vs float32 recorded.
- [ ] Eligibility checked using **model bytes PLUS exact `code_bytes`** and **decimal** 6,500,000 bytes, for **all 3 seeds**.
- [ ] Leaderboard reports the same bits+compressor across three seeds, mean ± SD quantized bpb, worst-seed total artifact size, and source config.
- [ ] Sliding-window and quantized measurements are not confused: do not report quantized sliding results unless directly measured by code.

## Report (final, separate polishing pass)

- [ ] 6–8 pages for the main final report, with appendix allowed if instructor accepts it; title and identity verified.
- [ ] Sections: question/hypothesis, setup, results, analysis, conclusion/limitations, plus one paragraph 'what we learned that we did not expect'.
- [ ] Approximate compute = 6 × total params × observed tokens; recurrence's extra block executions caveat noted.
- [ ] Historical Git hash and dirty state accurately reported; no invented experimental numbers or unverified run completions.
- [ ] Figures readable at export size; all tables/captions cited in body. Both plot scripts and raw summary CSVs included.
- [ ] No checkpoints, raw model weights, training shards or dataset files in submission ZIP/repository.
