#!/usr/bin/env python3
"""Zero-GPU early-step train loss diagnostics from ORIGINAL Mac logs.

Do not interpret these nats as validation bpb. Excludes any checkpoints where
baseline or comparison had already departed from constant LR 0.04.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'HW4_Iteration_02_Results'/'analysis'
DATA=ROOT/'outputs'/'sweeps'
MAP={'baseline':'hw4_01_baseline','leaky_relu2':'hw4_02_ablation',
     'residual_center':'hw4_02_ablation','stack':'hw4_03_stack','depth_recur':'hw4_02_ablation'}
SEEDS=(1337,42,7)

def load(name,seed):
    path=DATA/MAP[name]/f'{name}_s{seed}'/'train_log.jsonl'
    if not path.is_file():raise FileNotFoundError(f'Original run log not found: {path}')
    return {r['step']:r for l in path.read_text().splitlines() if l.strip() for r in [json.loads(l)]}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lines=['# Original study: paired early-step training loss diagnostic', '',
           '**NOT validation bpb.** Same seeds, same logged optimizer steps, with original learning rate still 0.04.',
           'The original 30-minute cap caused different token totals and LR warmdown timings. These early-step differences are descriptive.', '',
           '| Feature | Seed | Matched checkpoints | Mean delta train loss (nats/token) | Approx bpb equivalent (NOT val) |',
           '|---|---|---:|---:|---:|']
    all_vals={}
    for arm in ['leaky_relu2','residual_center','stack','depth_recur']:
        group=[]
        for seed in SEEDS:
            base=load('baseline',seed)
            other=load(arm,seed)
            steps=sorted(set(base)&set(other))
            filtered=[s for s in steps if s<=350 and abs(float(base[s]['lr'])-.04)<1e-8
                      and abs(float(other[s]['lr'])-.04)<1e-8]
            vals=[float(other[s]['loss'])-float(base[s]['loss']) for s in filtered]
            if not vals:
                lines.append(f'| {arm} | {seed} | 0 | no constant-LR overlap | -- |')
                continue
            v=mean(vals);group.append(v)
            lines.append(f'| {arm} | {seed} | {len(vals)} ({filtered[0]}-{filtered[-1]}) | {v:+.6f} | {v/(math.log(2)*2.4050283):+.6f} |')
        if group:all_vals[arm]=mean(group)
    lines+=['','**Seed-averaged matched early training-loss deltas:**']
    for arm,v in all_vals.items():
        lines.append(f'- {arm}: {v:+.6f} nats/token; equivalent scaling {v/(math.log(2)*2.4050283):+.6f} bpb (not measured validation).')
    lines+=['','The 2.405 bytes/token factor is taken from the prior first-2M-token validation metric as a unit conversion only.',
            'This diagnostic cannot replace new final validation at identical 1350-step/5400s protocols.',
            'In the original baseline seed 1337, step 350 had LR below 0.04, so that point is deliberately excluded.', '']
    path=OUT/'original_early_train_loss.md'
    path.write_text('\n'.join(lines))
    print(path)
    print('\n'.join(lines))

if __name__=='__main__':main()
