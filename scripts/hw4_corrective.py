#!/usr/bin/env python3
"""HW4 reviewer corrective experiments on a Mac, separate from original HW4 runs.

One arm / seed at a time, strict 1350 steps, 5400-second max cap.
Does not claim that time-capped runs reached 1350 steps.
Never overwrites the previous HW4 outputs or source files.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from statistics import mean, stdev

try:
    import yaml
except ImportError:
    sys.exit('PyYAML is required. Activate your NanoLM venv first.')

# The package is unzipped into the existing HW4 project.
# /project/scripts/hw4_corrective.py => parents[1] == project.
PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / 'HW4_Iteration_02_Results'
SWEEPS = RESULTS / 'sweeps'
OUTPUTS = RESULTS / 'outputs'
LOGS = RESULTS / 'logs'
ANALYSIS = RESULTS / 'analysis'
PROV = RESULTS / 'provenance'
PYTHON_DEFAULT = '/Users/mohit/LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm'
SEEDS = (1337, 42, 7)
MAX_STEPS = 1350
MAX_TIME = 5400
VAL_TOKENS = 2_097_152
TOKEN_PER_STEP = 16 * 512 * 2
TOKEN_BUDGET = 40_960_000
SOURCE_FILES = ('nanolm/config.py', 'nanolm/models/gpt.py', 'nanolm/tests/test_nanolm.py',
                'nanolm/quant.py', 'nanolm/compress.py', 'nanolm/train.py',
                'nanolm/sweep.py', 'nanolm/optim.py', 'nanolm/evaluate.py')
ARMS = {
    'baseline': {},
    'leaky_relu2': {'model.mlp': 'leaky_relu2'},
    'residual_center': {'model.residual_center': True},
    'stack': {'model.mlp': 'leaky_relu2', 'model.residual_center': True},
    'depth_recur': {'model.recur_layers': [2, 3], 'model.recur_start_frac': 0.35},
}


def nano_dir() -> Path:
    return Path(os.environ.get('NANOLM_DIR', PYTHON_DEFAULT)).expanduser().resolve()


def nano_py() -> str:
    p = os.environ.get('NANOLM_PYTHON')
    if p:
        return str(Path(p).expanduser().resolve())
    p = nano_dir() / '.venv/bin/python'
    return str(p) if p.exists() else sys.executable


def base_cfg() -> Path:
    return nano_dir() / 'nanolm/configs/laptop/L5_golf_mini.yaml'


def timestamp() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec='seconds')


def jload(p: Path, fallback=None):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return fallback


def savejson(p: Path, o) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(o, indent=2, sort_keys=True, default=str) + '\n')


def hashfile(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def snapshot() -> dict:
    d = nano_dir()
    data = {'created_at': timestamp(), 'python': nano_py(), 'platform': platform.platform(),
            'nanolm_dir': str(d), 'project': str(PROJECT), 'protocol': '1350_step_5400_sec_mps_fp32',
            'files': {}, 'git': {}}
    for rel in SOURCE_FILES + ('nanolm/configs/laptop/L5_golf_mini.yaml',):
        p = d / rel
        if p.is_file():
            data['files'][rel] = {'sha256': hashfile(p), 'bytes': p.stat().st_size}
    for key, cmd in [('commit', ['git', 'rev-parse', 'HEAD']),
                     ('dirty', ['git', 'status', '--porcelain', '--', 'nanolm'])]:
        try:
            s = subprocess.check_output(cmd, cwd=d, text=True, stderr=subprocess.DEVNULL, timeout=12).strip()
            data['git'][key] = s
        except Exception:
            data['git'][key] = 'unavailable'
    return data


def doctor(strict=False) -> None:
    d = nano_dir()
    print('HW4 corrective experiment doctor')
    print('project     :', PROJECT)
    print('professor   :', d)
    print('interpreter :', nano_py())
    print('L5 config   :', base_cfg())
    issues = []
    if not base_cfg().is_file():
        issues.append('L5_golf_mini.yaml not found; set NANOLM_DIR')
    for rel in SOURCE_FILES[:3]:
        if not (d / rel).is_file():
            issues.append('missing ' + rel)
    gpt = (d/'nanolm/models/gpt.py').read_text() if (d/'nanolm/models/gpt.py').is_file() else ''
    config = (d/'nanolm/config.py').read_text() if (d/'nanolm/config.py').is_file() else ''
    test = (d/'nanolm/tests/test_nanolm.py').read_text() if (d/'nanolm/tests/test_nanolm.py').is_file() else ''
    patched = 'if self.cfg.residual_center:' in gpt and 'residual_center: bool = False' in config
    print('residual_center source installed:', patched)
    if not patched:
        issues.append('original feature patch not found; keep the existing HW4 source patch installed')
    if 'residual_center' not in test:
        issues.append('feature causality test not found in test_nanolm.py')
    dat = d/'data/golf/fineweb10B_sp1024'
    train = sorted(dat.glob('*_train_*.bin'))
    val = sorted(dat.glob('*_val_*.bin'))
    print('FineWeb train shards:', len(train), 'val shards:', len(val))
    if not train or not val:
        issues.append('missing training/validation shards under NanoLM/data/golf')
    if {p.resolve() for p in train} & {p.resolve() for p in val}:
        issues.append('train and validation shards overlap')
    if sum(f.stat().st_size for f in val)//2 < VAL_TOKENS:
        issues.append('validation data contains fewer than the required 2M tokens')
    if not (d/'data/golf/tokenizers/fineweb_1024_bpe.model').is_file():
        issues.append('tokenizer file missing')
    if strict:
        try:
            s = subprocess.run([nano_py(), '-c', 'import torch, yaml; assert torch.backends.mps.is_available(); print(torch.__version__)'],
                               cwd=d, text=True, capture_output=True, timeout=40)
            if s.returncode:
                issues.append('MPS/PyTorch unavailable: ' + (s.stderr.strip() or s.stdout.strip())[:400])
            else:
                print('PyTorch version:', s.stdout.strip())
        except (OSError, subprocess.TimeoutExpired) as exc:
            issues.append(f'Unable to inspect torch: {exc}')
    prov = PROV/'source_snapshot.json'
    if prov.is_file():
        old = jload(prov, {})
        changed = [f for f, v in old.get('files', {}).items()
                   if not (d/f).exists() or hashfile(d/f) != v['sha256']]
        if changed:
            issues.append('source changed since test snapshot: ' + ', '.join(changed))
    if issues:
        for i in issues: print('ERROR:', i)
        raise SystemExit('Doctor FAILED; no training started.')
    print('Doctor PASSED. Existing HW4 outputs are not modified.')


def protocol():
    return {'steps':MAX_STEPS, 'time_sec':MAX_TIME, 'tokens_per_step':TOKEN_PER_STEP,
            'first_val_tokens':VAL_TOKENS, 'device':'mps', 'precision':'fp32',
            'train_sampler':'sequential', 'seeds':list(SEEDS), 'max_l5_tokens':TOKEN_BUDGET,
            'training_schedule':'wsd (original L5 recipe)',
            'warning':'Old 1800s arms cannot serve as equal-schedule comparators.'}


def prepare():
    doctor(strict=True)
    for p in (RESULTS, SWEEPS, OUTPUTS, LOGS, ANALYSIS, PROV):
        p.mkdir(parents=True, exist_ok=True)
    existing = PROV/'protocol.json'
    if existing.is_file() and jload(existing) != protocol():
        raise SystemExit('Protocol file changed. Refusing to overwrite earlier corrective protocol.')
    savejson(existing, protocol())
    for arm, changes in ARMS.items():
        spec = {
            'name':f'hw4_corrective_1350_{arm}',
            'base':str(base_cfg()),
            'out_dir':str(OUTPUTS),
            'seeds':list(SEEDS),
            'common':{'train.max_steps':MAX_STEPS, 'train.max_time_sec':MAX_TIME,
                      'train.compile':False, 'train.save_checkpoint':True,
                      'eval.final_eval_tokens':VAL_TOKENS, 'eval.sliding_stride':0,
                      'device':'mps','precision':'fp32',
                      'export.quant_bits':8, 'export.compressor':'zlib',
                      'export.budget_mb':6.5},
            'runs':[{'name':arm,'overrides':changes}] if changes else [{'name':arm}],
        }
        path = SWEEPS/f'{arm}.yaml'
        if path.is_file() and yaml.safe_load(path.read_text()) != spec:
            raise SystemExit(f'Existing {path} has configuration drift; no files overwritten.')
        path.write_text(yaml.safe_dump(spec, sort_keys=False))
    print('Prepared all 5 arms; outputs:', RESULTS)
    print('IMPORTANT: run `test` before `run` to save an actual pytest log.')


def verify_sweeps():
    if not (PROV/'protocol.json').is_file():
        raise SystemExit('First run: python scripts/hw4_corrective.py prepare')
    if jload(PROV/'protocol.json') != protocol():
        raise SystemExit('Protocol changed: experiment version mismatch.')
    for arm, changes in ARMS.items():
        p = SWEEPS/f'{arm}.yaml'
        if not p.is_file(): raise SystemExit(f'Missing {p}; rerun prepare.')
        s = yaml.safe_load(p.read_text())
        required={'train.max_steps':MAX_STEPS, 'train.max_time_sec':MAX_TIME,
                  'device':'mps', 'precision':'fp32', 'eval.final_eval_tokens':VAL_TOKENS,
                  'eval.sliding_stride':0}
        for k, v in required.items():
            if s.get('common',{}).get(k) != v: raise SystemExit(f'Invalid {p}: {k}')
        if s.get('out_dir') != str(OUTPUTS) or s.get('base') != str(base_cfg()):
            raise SystemExit(f'Invalid path drift in {p}.')
        if s.get('seeds') != list(SEEDS): raise SystemExit(f'Invalid seeds in {p}.')
        expected={'name':arm,'overrides':changes} if changes else {'name':arm}
        if s['runs'] != [expected]: raise SystemExit(f'Unexpected feature changes in {p}')


def test():
    doctor(strict=True)
    p = PROV/'pytest_feature.log'
    p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [nano_py(), '-m', 'pytest', 'nanolm/tests/test_nanolm.py', '-q']
    print('Testing source:', ' '.join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=nano_dir(), text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT)
    p.write_text(f'CMD: {cmd}\nAT: {timestamp()}\n\n{proc.stdout}\nRETURN_CODE: {proc.returncode}\n')
    print(proc.stdout[-2000:])
    if proc.returncode: raise SystemExit('Tests failed; see '+str(p))
    savejson(PROV/'source_snapshot.json', snapshot())
    backup=PROV/'source_snapshot'
    backup.mkdir(parents=True,exist_ok=True)
    for rel in SOURCE_FILES:
        src=nano_dir()/rel
        if src.is_file(): shutil.copy2(src, backup/Path(rel).name)
    print('Saved PASS pytest log and SHA-256 source manifest to:',PROV)


def run_path(arm: str, seed: int) -> Path:
    return OUTPUTS/'sweeps'/f'hw4_corrective_1350_{arm}'/f'{arm}_s{seed}'


def evaluate_run(arm: str, seed: int) -> dict:
    p = run_path(arm, seed)
    d = {'arm':arm, 'seed':seed, 'path':str(p), 'state':'not_started', 'compatible':False}
    metrics = jload(p/'metrics.json')
    if metrics is None:
        if (p/'CLAIM').exists(): d['state']='in_progress_or_orphan_claim'
        elif (p/'stdout.log').exists(): d['state']='partial_log_no_metrics'
        return d
    try:
        cfg = yaml.safe_load((p/'config.yaml').read_text())
        assert cfg['name'] == arm and int(cfg['seed']) == seed
        assert int(cfg['train']['max_steps']) == MAX_STEPS
        assert float(cfg['train']['max_time_sec']) == MAX_TIME
        assert cfg['device'] == 'mps' and cfg['precision'] == 'fp32'
        assert int(cfg['eval']['final_eval_tokens']) == VAL_TOKENS
        assert int(cfg['eval']['sliding_stride']) == 0
        assert cfg['data']['source'] == 'shards'
        assert cfg['data']['sampler'] == 'sequential'
        assert int(metrics['val_tokens']) >= VAL_TOKENS-512
        assert math.isfinite(float(metrics['val_bpb']))
        assert int(metrics['tokens_seen']) == int(metrics['steps'])*TOKEN_PER_STEP
        assert int(metrics['steps']) <= MAX_STEPS
        assert int(metrics['tokens_seen']) <= TOKEN_BUDGET
        assert float(metrics['train_time_sec']) <= MAX_TIME+180
        assert (p/'model.pt').is_file()
        assert (p/'meta.json').is_file()
        for k,v in ARMS[arm].items():
            area, key = k.split('.')
            assert cfg[area][key] == v
        if arm == 'baseline':
            assert cfg['model']['mlp'] == 'relu2' and not cfg['model']['residual_center']
            assert not cfg['model']['recur_layers']
        if arm == 'leaky_relu2': assert not cfg['model']['residual_center']
        if arm == 'residual_center': assert cfg['model']['mlp'] == 'relu2'
        if arm == 'stack':
            assert cfg['model']['mlp'] == 'leaky_relu2' and cfg['model']['residual_center']
        d.update({k:metrics[k] for k in ('val_bpb','steps','tokens_seen','train_time_sec','tok_per_sec')})
        d['state'] = 'complete_1350' if int(metrics['steps']) == MAX_STEPS else 'time_capped_early'
        d['compatible'] = d['state']=='complete_1350'
    except (KeyError, ValueError, OSError, TypeError, AssertionError) as e:
        d['state'] = 'PROTOCOL_MISMATCH'; d['reason']=str(e)
    return d


def write_arm_summary(arm: str):
    states = [evaluate_run(arm, s) for s in SEEDS]
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    savejson(ANALYSIS/f'{arm}_status.json',states)
    full = [r for r in states if r['compatible']]
    txt = [f'# HW4 corrective: {arm}', '',
           f'Experiment: 1350 steps, 5400 s maximum, MPS fp32, first {VAL_TOKENS:,} validation tokens, 3 seeds.',
           'The learning-rate schedule differs from the previous 1800-second experiment; do not pool old and new outcomes.', '',
           '| Seed | Status | Steps | Tokens | Train min | tok/s | Val bpb |',
           '|---|---|---:|---:|---:|---:|---:|']
    for r in states:
        txt.append('| {seed} | {state} | {steps} | {tokens} | {minutes} | {speed} | {bpb} |'.format(
            seed=r['seed'],state=r['state'], steps=r.get('steps','--'),tokens=r.get('tokens_seen','--'),
            minutes=(f"{r['train_time_sec']/60:.1f}" if 'train_time_sec' in r else '--'),
            speed=r.get('tok_per_sec','--'),bpb=(f"{r['val_bpb']:.6f}" if 'val_bpb' in r else '--')))
    txt += ['',f'Completed full 1350-step seeds: {len(full)}/3.']
    if len(full)==3:
        b=[float(r['val_bpb']) for r in full]
        txt += [f'**Mean +/- sample SD:** {mean(b):.6f} +/- {stdev(b):.6f} bpb.', '']
    elif any(r['state']=='time_capped_early' for r in states):
        txt += ['**WARNING:** At least one seed reached the official 5400-second time cap before 1350 steps. Do NOT call it an equal-step result.', '']
    (ANALYSIS/f'{arm}.md').write_text('\n'.join(txt)+'\n')
    return states


def all_summaries():
    for arm in ARMS: write_arm_summary(arm)
    rows=[]
    for arm in ARMS:
        for d in [evaluate_run(arm,s) for s in SEEDS]:
            rows.append(d)
    with (ANALYSIS/'run_status.csv').open('w',newline='') as f:
        keys=['arm','seed','state','compatible','steps','tokens_seen','train_time_sec','tok_per_sec','val_bpb','path','reason']
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
    summary=['# HW4 corrective comparison', '',
             '**Do not compare 1800-second original runs to 5400-second corrected runs as matched experiments.**',
             'All scores below are the first 2,097,152 validation tokens, without sliding.', '',
             '| Arm | Complete 1350-step seeds | Mean bpb | SD bpb | Mean tokens |',
             '|---|---:|---:|---:|---:|']
    by_arm={}
    for arm in ARMS:
        v=[d for d in rows if d['arm']==arm and d['compatible']]
        by_arm[arm]={d['seed']:d for d in v}
        summary.append(f"| {arm} | {len(v)}/3 | {mean([x['val_bpb'] for x in v]):.6f}" +
                       (f" | {stdev([x['val_bpb'] for x in v]):.6f}" if len(v)>1 else ' | --') +
                       (f" | {mean([x['tokens_seen'] for x in v]):.0f} |" if v else ' | -- |') if v
                       else f'| {arm} | 0/3 | -- | -- | -- |')
    summary += ['', '## Matched paired deltas (new protocol only)', '',
                '| Arm versus baseline | Matched seeds | Individual bpb deltas | Mean delta |',
                '|---|---:|---|---:|']
    b=by_arm['baseline']
    for arm in [a for a in ARMS if a!='baseline']:
        keys=sorted(set(b)&set(by_arm[arm]))
        deltas=[by_arm[arm][k]['val_bpb']-b[k]['val_bpb'] for k in keys]
        row='; '.join(f's{k} {v:+.6f}' for k,v in zip(keys,deltas))
        summary.append(f"| {arm} | {len(keys)} | {row or '--'} | {mean(deltas):+.6f} |" if deltas
                       else f'| {arm} | 0 | -- | -- |')
    if by_arm['stack'] and by_arm['leaky_relu2'] and by_arm['residual_center']:
        summary += ['', '## Leave-one-out effects inside the stack', '',
                    '| Removed from stack | Matched seeds | Per-seed stack minus LOO bpb | Mean delta |',
                    '|---|---:|---|---:|']
        for feature, other in [('leaky_relu2','residual_center'),('residual_center','leaky_relu2')]:
            keys=sorted(set(by_arm['stack']) & set(by_arm[other]))
            ds=[by_arm['stack'][k]['val_bpb']-by_arm[other][k]['val_bpb'] for k in keys]
            summary.append(f'| {feature} | {len(keys)} | '+ '; '.join(f's{k} {v:+.6f}' for k,v in zip(keys,ds))+
                           f' | {mean(ds):+.6f} |' if ds else f'| {feature} | 0 | -- | -- |')
    summary += ['', 'Interpretation rules:',
                '- An early time-capped run is NOT comparable to a 1350-step run. Do not silently include it.',
                '- No p-values or 2x-baseline-SD screens are carried over from the confounded original work.',
                '- Three seeds are exploratory. Report paired differences and uncertainty, not proven causality from p-values.',
                '- Even matched new runs share the same validation set for selection and reporting; disclose selection bias.',
                '- L5 full reproduction (2500 steps, or capped at 5400 sec) is a separate question.', '']
    (ANALYSIS/'matched_comparison.md').write_text('\n'.join(summary)+'\n')
    return rows


def lock_acquire() -> Path:
    RESULTS.mkdir(parents=True,exist_ok=True)
    lock = RESULTS/'.training.lock'
    if lock.exists():
        try:
            p=int(lock.read_text().strip())
            os.kill(p,0)
        except ProcessLookupError:
            lock.unlink()
        except (OSError, ValueError):
            raise SystemExit('Runner lock exists; inspect ongoing processes before deleting it.')
        else: raise SystemExit(f'Another corrective training launcher is running: PID {p}')
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    return lock


def run_arm(arm: str, seeds: list[int], dry_run=False):
    doctor(strict=True)
    verify_sweeps()
    if not (PROV/'pytest_feature.log').is_file() or not (PROV/'source_snapshot.json').is_file():
        raise SystemExit('Missing actual PASS pytest evidence: run test first.')
    for seed in seeds:
        if seed not in SEEDS: raise SystemExit('Only seeds 1337, 42, 7 are approved.')
    p=SWEEPS/f'{arm}.yaml'
    if dry_run:
        cmd=[nano_py(),'-m','nanolm.sweep','--sweep',str(p),'--seeds',*[str(s) for s in seeds], '--dry-run']
        subprocess.run(cmd,cwd=nano_dir(),check=True)
        return
    lock=lock_acquire()
    try:
        for seed in seeds:
            status=evaluate_run(arm,seed)
            if status['state'] in ('complete_1350','time_capped_early'):
                print(f"SKIP already finished {arm} seed={seed}: {status['state']}\n",flush=True)
                continue
            if status['state'] == 'PROTOCOL_MISMATCH':
                raise SystemExit(f"Existing {arm} seed={seed} has protocol mismatch; refuse overwrite.")
            rd=run_path(arm,seed)
            if (rd/'CLAIM').is_file():
                raise SystemExit(f'Orphaned or active CLAIM at {rd}; inspect process before retrying.')
            log=LOGS/f'{arm}_s{seed}.launcher.log'
            LOGS.mkdir(parents=True, exist_ok=True)
            cmd=[nano_py(),'-m','nanolm.sweep','--sweep',str(p),'--seeds',str(seed)]
            print('START',arm,seed,'at',timestamp(),flush=True)
            print('CMD:', ' '.join(cmd),flush=True)
            print('Upstream stdout:',rd/'stdout.log',flush=True)
            with log.open('a') as f:
                f.write(f'\nSTART {timestamp()} {cmd}\n')
                f.flush()
                # macOS caffeinate while launching the upstream sweep.
                effective= ['/usr/bin/caffeinate','-i','-s',*cmd] if platform.system()=='Darwin' and Path('/usr/bin/caffeinate').is_file() else cmd
                proc = subprocess.Popen(effective,cwd=nano_dir(),stdout=f,stderr=subprocess.STDOUT)
                try:
                    while proc.poll() is None:
                        time.sleep(20)
                        savejson(RESULTS/'heartbeat.json',{'arm':arm,'seed':seed,'pid':proc.pid,
                                 'time':timestamp(),'run_state':evaluate_run(arm,seed)['state'],
                                 'upstream_log':str(rd/'stdout.log')})
                    f.write(f'END {timestamp()} returncode={proc.returncode}\n')
                    f.flush()
                except KeyboardInterrupt:
                    proc.terminate();proc.wait(timeout=30)
                    print('Interrupted. A partially started run is not resumable from weights; completed seeds remain.',flush=True)
                    raise
            status=evaluate_run(arm,seed)
            print('END',arm,seed,'status=',status['state'],'bpb=',status.get('val_bpb'),flush=True)
            all_summaries()
            pack_small()
            if proc.returncode != 0 or status['state'] not in ('complete_1350','time_capped_early'):
                raise SystemExit(f'Run failed; inspect {rd}/stdout.log. No further seed started.')
            if status['state']=='time_capped_early':
                print('WARNING: time cap ended this seed early. It is not matched-1350 evidence.',flush=True)
        print('Finished arm:',arm,'at',timestamp(),flush=True)
    finally:
        lock.unlink(missing_ok=True)


def pack_small(include_artifact=False):
    zip_path = RESULTS/'HW4_Reviewer_Corrective_Evidence.zip'
    include=[]
    for root in (PROV, SWEEPS, ANALYSIS, LOGS):
        if root.exists(): include += [p for p in root.rglob('*') if p.is_file()]
    for arm in ARMS:
        for seed in SEEDS:
            rd=run_path(arm,seed)
            for name in ('metrics.json','meta.json','config.yaml','train_log.jsonl','eval_log.jsonl','stdout.log'):
                if (rd/name).is_file():include.append(rd/name)
    if include_artifact:
        p=RESULTS/'artifacts'
        if p.exists(): include += [x for x in p.iterdir() if x.is_file()]
    include=sorted(set(include))
    tmp=zip_path.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for path in include:z.write(path,path.relative_to(RESULTS))
    tmp.replace(zip_path)
    print('Evidence ZIP:',zip_path, 'bytes:',zip_path.stat().st_size)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='cmd',required=True)
    for c in ('doctor','prepare','test','status','analyze','pack'):
        a=sub.add_parser(c)
        if c=='pack': a.add_argument('--with-artifact',action='store_true')
    r=sub.add_parser('run');r.add_argument('arm',choices=ARMS);r.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));r.add_argument('--dry-run',action='store_true')
    args=ap.parse_args()
    if args.cmd=='doctor': doctor(strict=True)
    if args.cmd=='prepare':prepare()
    if args.cmd=='test':test()
    if args.cmd=='run':run_arm(args.arm,args.seeds,args.dry_run)
    if args.cmd in ('status','analyze'):
        if args.cmd=='analyze': all_summaries()
        for arm in ARMS:
            vals=write_arm_summary(arm)
            print(f'{arm:18s}', ' / '.join(f"s{r['seed']}={r['state']}" for r in vals))
        print('Results:',RESULTS)
        print('Analyses:',ANALYSIS/'matched_comparison.md')
    if args.cmd=='pack':pack_small(include_artifact=args.with_artifact)


if __name__=='__main__':
    main()
