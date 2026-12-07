#!/usr/bin/env python3
"""HW4 Parameter Golf: isolated, resumable, review-gated research pipeline.

No training begins without an explicit `run STAGE`. Every stage executes sequentially,
checks resource/budget constraints, analyzes completed outputs, and writes a report section.
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from statistics import mean, stdev

import yaml

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1337, 42, 7)
MAX_TOKENS = 2500 * 16 * 512 * 2
OFFICIAL_CAP = 5400
VAL_TOKENS = 2097152
SIZE_LIMIT = 6_500_000
DEFAULT_NANOLM = Path('/Users/mohit/LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm')
UPSTREAM_URL = 'https://github.com/lkk688/DeepDataMiningLearning/blob/main/DeepDataMiningLearning/llm/TUTORIAL_nanolm.md'
TECHNIQUES = {
    'leaky_relu2': {'model.mlp': 'leaky_relu2'},
    'depth_recur': {'model.recur_layers': [2, 3], 'model.recur_start_frac': 0.35},
    'residual_center': {'model.residual_center': True},
}
STAGES = ('baseline', 'ablation', 'stack', 'loo', 'compression')
STAGE_SWEEPS = {'baseline': 'hw4_01_baseline', 'ablation': 'hw4_02_ablation',
                'stack': 'hw4_03_stack', 'loo': 'hw4_04_loo'}

def llm_dir() -> Path:
    return Path(os.environ.get('NANOLM_DIR', DEFAULT_NANOLM)).expanduser().resolve()

def python_bin() -> Path:
    p = os.environ.get('NANOLM_PYTHON')
    if p:
        return Path(p).expanduser().absolute()
    venv = llm_dir() / '.venv/bin/python'
    return venv.absolute() if venv.is_file() else Path(sys.executable).absolute()

def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec='seconds')

def write_json(p: Path, value) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, default=str) + '\n')

def read_json(p: Path, default=None):
    return json.loads(p.read_text()) if p.is_file() else default

def read_budget() -> dict:
    p = ROOT/'checkpoints/budget.json'
    if not p.is_file():
        raise RuntimeError('No initialized budget. Run: python scripts/hw4.py init --cap-sec 1800')
    data = read_json(p)
    if not 1 <= int(data['cap_sec']) <= OFFICIAL_CAP:
        raise RuntimeError('Recorded budget outside HW4 limit')
    return data

def sweep_file(stage: str) -> Path:
    return ROOT/'configs'/f'{STAGE_SWEEPS[stage]}.yaml'

def stage_root(stage: str) -> Path:
    return ROOT/'outputs/sweeps'/STAGE_SWEEPS[stage]

def base_config() -> Path:
    return llm_dir()/'nanolm/configs/laptop/L5_golf_mini.yaml'

def sweep_spec(stage: str, cap: int, features=()) -> dict:
    common = {
        'train.max_time_sec': int(cap),
        'train.max_steps': 2500,
        'train.save_checkpoint': True,
        'train.compile': False,
        'eval.final_eval_tokens': VAL_TOKENS,
        'eval.sliding_stride': 0,
        'export.quant_bits': 8,
        'export.compressor': 'lzma',
        'export.budget_mb': 6.5,
        'device': 'mps',
        'precision': 'fp32',
    }
    if stage == 'baseline':
        runs = [{'name': 'baseline'}]
    elif stage == 'ablation':
        runs = [{'name': name, 'overrides': changes} for name, changes in TECHNIQUES.items()]
    elif stage == 'stack':
        combined = {}
        for f in features:
            combined.update(TECHNIQUES[f])
        runs = [{'name': 'stack', 'overrides': combined}]
    else:
        runs = []
        if len(features) >= 3:
            for omitted in features:
                combined = {}
                for f in features:
                    if f != omitted:
                        combined.update(TECHNIQUES[f])
                runs.append({'name': f'loo_without_{omitted}', 'overrides': combined})
    return {
        'name': STAGE_SWEEPS[stage],
        'base': str(base_config()),
        'out_dir': str(ROOT/'outputs'),
        'seeds': list(SEEDS),
        'common': common,
        'runs': runs,
    }

def write_sweep(stage: str, cap: int, features=()) -> None:
    f = sweep_file(stage)
    f.parent.mkdir(parents=True, exist_ok=True)
    d = sweep_spec(stage, cap, features)
    f.write_text(yaml.safe_dump(d, sort_keys=False))

def assert_protocol() -> None:
    """Fail before GPU execution if stage YAMLs mix unapproved config changes."""
    baseline = sweep_spec('baseline', read_budget()['cap_sec'])
    for stage in STAGE_SWEEPS:
        f = sweep_file(stage)
        if not f.is_file():
            continue
        spec = yaml.safe_load(f.read_text())
        if spec['base'] != baseline['base'] or spec['common'] != baseline['common']:
            raise RuntimeError(f'Protocol drift: base/common overrides differ in {f}')
        if spec.get('out_dir') != str(ROOT/'outputs'):
            raise RuntimeError(f'Output path drift in {f}')
        if stage == 'baseline':
            expected = [{'name':'baseline'}]
        elif stage == 'ablation':
            expected = [{'name':name,'overrides':delta} for name,delta in TECHNIQUES.items()]
        elif selection():
            expected = sweep_spec(stage,read_budget()['cap_sec'],selection())['runs']
        else:
            continue
        if spec.get('runs',[]) != expected:
            raise RuntimeError(f'Unexpected arm/override set in {f}; refuse to run')


def assert_same_budget(budget: dict) -> None:
    for stage in STAGE_SWEEPS:
        file = sweep_file(stage)
        if file.is_file():
            spec = yaml.safe_load(file.read_text())
            common = spec.get('common', {})
            assert int(common['train.max_time_sec']) == budget['cap_sec'], f'cap mismatch in {file}'
            assert common['eval.final_eval_tokens'] == VAL_TOKENS, f'val length mismatch in {file}'
            assert common['export.budget_mb'] == 6.5
            assert spec['seeds'] == list(SEEDS)

def init(cap_sec: int) -> None:
    if not 60 <= cap_sec <= OFFICIAL_CAP:
        raise ValueError('Choose cap between 60 and 5400 seconds; 1800 is the deadline example')
    if not base_config().is_file():
        raise FileNotFoundError(f'Missing upstream baseline: {base_config()}')
    old = read_json(ROOT/'checkpoints/budget.json')
    if old and old['cap_sec'] != cap_sec:
        any_metrics = list((ROOT/'outputs').rglob('metrics.json')) if (ROOT/'outputs').exists() else []
        if any_metrics:
            raise RuntimeError('Cannot change cap when trained runs exist; use a separate copy of the project.')
    budget = {'cap_sec': cap_sec, 'max_steps': 2500, 'max_tokens': MAX_TOKENS,
              'validation_tokens': VAL_TOKENS, 'seeds': list(SEEDS),
              'mode': 'full L5 cap' if cap_sec == OFFICIAL_CAP else 'shortened equal-cap deadline experiment',
              'initialized_at': old.get('initialized_at', now()) if old else now(),
              'nanolm_dir': str(llm_dir())}
    write_json(ROOT/'checkpoints/budget.json', budget)
    write_sweep('baseline', cap_sec)
    write_sweep('ablation', cap_sec)
    if read_json(ROOT/'checkpoints/selection.json'):
        chosen = read_json(ROOT/'checkpoints/selection.json')['features']
        write_sweep('stack', cap_sec, chosen)
        write_sweep('loo', cap_sec, chosen)
    for folder in ('report/sections', 'report/figures', 'analysis', 'docs', 'checkpoints'):
        (ROOT/folder).mkdir(parents=True, exist_ok=True)
    print(f'[init] mode: {budget["mode"]}; cap={cap_sec}s, seeds={SEEDS}, <= {MAX_TOKENS:,} tokens')
    print('[init] baseline sweep:', sweep_file('baseline'))
    print('[init] ablation sweep:', sweep_file('ablation'))
    report_assemble()

def data_check() -> dict:
    golf = llm_dir()/'data/golf'
    data_dir = golf/'fineweb10B_sp1024'
    tok = golf/'tokenizers/fineweb_1024_bpe.model'
    train = sorted(data_dir.glob('*_train_*.bin')) if data_dir.exists() else []
    val = sorted(data_dir.glob('*_val_*.bin')) if data_dir.exists() else []
    distinct = set(p.resolve() for p in train).isdisjoint(p.resolve() for p in val)
    return {'data_dir': str(data_dir), 'tokenizer': str(tok),
            'train_shards': len(train), 'val_shards': len(val),
            'train_bytes': sum(p.stat().st_size for p in train),
            'val_bytes': sum(p.stat().st_size for p in val),
            'train_val_disjoint': distinct, 'tokenizer_exists': tok.is_file(),
            'train_tokens_uint16_approx': sum(p.stat().st_size for p in train)//2}

def doctor(strict: bool = False) -> bool:
    d = llm_dir()
    info = data_check()
    print('Project:', ROOT, '\nNanoLM:', d, '\nPython:', python_bin())
    print('Baseline:', base_config(), 'present:', base_config().is_file())
    for k,v in info.items(): print(f'  {k}: {v}')
    cfg = (d/'nanolm/config.py').read_text() if (d/'nanolm/config.py').is_file() else ''
    gpt = (d/'nanolm/models/gpt.py').read_text() if (d/'nanolm/models/gpt.py').is_file() else ''
    patched = 'residual_center: bool = False' in cfg and 'if self.cfg.residual_center:' in gpt
    print('Original research feature installed:', patched)
    budget = read_json(ROOT/'checkpoints/budget.json')
    if budget:
        print('Budget:', budget['mode'], '| cap seconds:', budget['cap_sec'])
        assert_same_budget(budget)
        assert_protocol()
    else:
        print('Budget: not initialized')
    problems = []
    if not base_config().is_file(): problems.append('L5 config is missing')
    if not info['train_shards'] or not info['val_shards']: problems.append('training or validation shard missing')
    if info['train_tokens_uint16_approx'] < MAX_TOKENS: problems.append('training shard capacity smaller than 41M-token study')
    if info['val_bytes']//2 < VAL_TOKENS: problems.append('validation shard capacity below first 2M evaluation tokens')
    if not info['train_val_disjoint']: problems.append('TRAIN AND VAL SHARDS OVERLAP')
    if not info['tokenizer_exists']: problems.append('SentencePiece tokenizer missing')
    if strict and not patched: problems.append('novel feature not installed; run feature-install')
    for x in problems: print('ERROR:', x)
    return not problems

def test_feature() -> None:
    cmd = [str(python_bin()), '-m', 'pytest', 'nanolm/tests/test_nanolm.py', '-q']
    print('[test]', shlex.join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=llm_dir())
    if proc.returncode:
        raise RuntimeError('Feature tests failed. Do not train HW4 ablations.')
    write_json(ROOT/'checkpoints/feature_verified.json', {
        'tested_at': now(), 'python': str(python_bin()),
        'config_sha256': sha256(llm_dir()/'nanolm/config.py'),
        'gpt_sha256': sha256(llm_dir()/'nanolm/models/gpt.py'),
        'tests_sha256': sha256(llm_dir()/'nanolm/tests/test_nanolm.py'),
    })

def sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()

def feature_verified() -> bool:
    old = read_json(ROOT/'checkpoints/feature_verified.json')
    if not old: return False
    try:
        return (old['gpt_sha256'] == sha256(llm_dir()/'nanolm/models/gpt.py')
                and old['config_sha256'] == sha256(llm_dir()/'nanolm/config.py')
                and old['tests_sha256'] == sha256(llm_dir()/'nanolm/tests/test_nanolm.py'))
    except OSError:
        return False

def expected_jobs(stage: str) -> list[tuple[str,int,Path]]:
    if stage == 'compression':
        return [('stack', seed, stage_root('stack')/f'stack_s{seed}') for seed in SEEDS]
    if stage == 'loo' and 1 <= len(selection()) <= 2:
        # With <=2 techniques, each leave-one-out config is literally the
        # same independently trained baseline/isolated ablation. Reuse that
        # exact 3-seed evidence rather than re-running an identical condition.
        jobs = []
        for omitted in selection():
            remaining = [f for f in selection() if f != omitted]
            name = 'baseline' if not remaining else remaining[0]
            src_stage = 'baseline' if not remaining else 'ablation'
            jobs.extend((f'loo_without_{omitted}', seed,
                         stage_root(src_stage)/f'{name}_s{seed}') for seed in SEEDS)
        return jobs
    file = sweep_file(stage)
    if not file.is_file(): return []
    spec = yaml.safe_load(file.read_text())
    return [(run['name'], seed, stage_root(stage)/f'{run["name"]}_s{seed}')
            for run in spec.get('runs', []) for seed in SEEDS]

def valid_run(path: Path, strict: bool=True) -> tuple[bool, str]:
    mf = path/'metrics.json'
    if not mf.is_file(): return False, 'metrics.json missing'
    try:
        m = read_json(mf)
        c = yaml.safe_load((path/'config.yaml').read_text())
        if not math.isfinite(float(m['val_bpb'])): return False, 'non-finite bpb'
        if int(m['tokens_seen']) > MAX_TOKENS: return False, 'training token cap exceeded'
        if float(m['train_time_sec']) > OFFICIAL_CAP + 120: return False, 'training wall cap exceeded'
        if c['eval']['final_eval_tokens'] != VAL_TOKENS: return False, 'unexpected validation window'
        if c['data']['source'] != 'shards': return False, 'not training on shards'
        if c['data']['sampler'] != 'sequential': return False, 'sampler mismatch'
        if c['train']['max_steps'] > 2500: return False, 'steps exceed cap'
        if c['train']['batch_size'] * c['train']['seq_len'] * c['train']['grad_accum'] * c['train']['max_steps'] > MAX_TOKENS:
            return False, 'configured token budget exceeded'
        if read_budget()['cap_sec'] != int(c['train']['max_time_sec']): return False, 'cap mismatch'
        if float(m.get('val_tokens', 0)) < 1_900_000: return False, 'final evaluation too short'
        if not (path/'model.pt').is_file(): return False, 'checkpoint missing for compression'
        if not (path/'meta.json').is_file(): return False, 'provenance missing'
        return True, 'valid'
    except (KeyError, ValueError, TypeError, OSError) as e:
        return False, f'malformed/incomplete run: {e}'

def completion(stage: str) -> dict:
    entries = []
    for name, seed, path in expected_jobs(stage):
        if stage == 'compression':
            good = compression_rows_complete(path)
            issue = 'complete 6-cell compression grid' if good else 'incomplete/missing compression grid'
        else:
            good, issue = valid_run(path, True)
        entries.append({'name': name, 'seed': seed, 'path': str(path), 'done': good, 'detail': issue})
    return {'stage': stage, 'n_total':len(entries), 'n_done':sum(e['done'] for e in entries), 'jobs':entries,
            'complete': bool(entries) and all(e['done'] for e in entries)}

def selection() -> tuple[str,...]:
    d=read_json(ROOT/'checkpoints/selection.json', {})
    return tuple(d.get('features',[]))

def select_features(features: list[str]):
    if not completion('baseline')['complete'] or not completion('ablation')['complete']:
        raise RuntimeError('Finish baseline and isolated ablations (3 seeds each) before selection.')
    if not features or len(features)>3 or len(set(features))!=len(features) or any(f not in TECHNIQUES for f in features):
        raise ValueError(f'Choose 1..3 unique features from {list(TECHNIQUES)}')
    if completion('stack')['n_done'] > 0:
        raise RuntimeError('Stack results exist; do not change selected features after training.')
    write_json(ROOT/'checkpoints/selection.json', {'features':features,'selected_at':now(),
          'reason':'Explicit researcher choice; see ablation results. Do not assume wins are additive.'})
    cap = read_budget()['cap_sec']
    write_sweep('stack',cap,features)
    write_sweep('loo',cap,features)
    print('[selection] chosen features:', ', '.join(features))
    print('[selection] stack + LOO configs saved. For <=2 features, LOO reuses corresponding isolated arms.')

def status() -> None:
    d=read_json(ROOT/'checkpoints/budget.json')
    print('HW4 research status',now())
    if d: print('budget:', d['mode'],'| per-run train cap:',d['cap_sec'],'seconds')
    else: print('NOT INITIALIZED')
    print('research feature passed tests:', feature_verified())
    print('selected:', ', '.join(selection()) or '(none)')
    for stage in STAGES:
        stat=completion(stage)
        print(f"{stage:12s}: {stat['n_done']:>2}/{stat['n_total']:<2} done")
        for item in stat['jobs']:
            if not item['done']:
                print(f"    pending {item['name']} seed={item['seed']}: {item['detail']}")
    h=read_json(ROOT/'checkpoints/active.json')
    if h:
        print('last stage:',h.get('stage'),'| status:',h.get('state'),'| updated:',h.get('updated_at'))
        print('log:',h.get('log'))
        if h.get('tail'): print('last output:\n'+h['tail'][-1500:])

def read_tail(f: Path, max_bytes=4000) -> str:
    try:
        with f.open('rb') as fp:
            fp.seek(0, os.SEEK_END)
            n = fp.tell()
            fp.seek(max(0, n-max_bytes))
            return fp.read().decode('utf8','replace')
    except OSError:
        return ''

def run_logged(cmd: list[str], label: str, log: Path, stage: str) -> None:
    log.parent.mkdir(parents=True,exist_ok=True)
    print('[exec]', shlex.join(cmd),'\n[log]',log,flush=True)
    stage_start=time.monotonic()
    last_report = time.monotonic()
    # macOS: prevent idle sleep while a foreground research stage is active.
    # This does not override the normal lid-closed sleep behavior.
    effective_cmd = (['/usr/bin/caffeinate', '-i', *cmd] if sys.platform == 'darwin' and Path('/usr/bin/caffeinate').is_file() else cmd)
    with log.open('a') as out:
        out.write(f'\n=== {now()} START {label} ===\n')
        out.flush()
        proc = subprocess.Popen(effective_cmd,cwd=llm_dir(),stdout=out,stderr=subprocess.STDOUT,start_new_session=True,
                                env={**os.environ,'PYTHONPATH': str(llm_dir())+os.pathsep+os.environ.get('PYTHONPATH','')})
        active = ROOT/'checkpoints/active.json'
        def snapshot(state):
            write_json(active, {'stage':stage,'state':state,'updated_at':now(),
              'seconds_elapsed':round(time.monotonic()-stage_start), 'pid':proc.pid,
              'log':str(log),'tail':read_tail(log)})
        try:
            while proc.poll() is None:
                time.sleep(20)
                # Heartbeat is available at any point; a full checkpoint is printed every 2h.
                snapshot('running')
                if time.monotonic()-last_report >= 7200:
                    print(f'[2h checkpoint] {label}: {time.monotonic()-stage_start:.0f}s, latest log:\n{read_tail(log,1200)}',flush=True)
                    last_report=time.monotonic()
            snapshot('completed' if proc.returncode==0 else f'failed: rc={proc.returncode}')
            if proc.returncode:
                raise RuntimeError(f'Command failed rc={proc.returncode}; see {log}\n{read_tail(log)}')
        except KeyboardInterrupt:
            print('[interrupt] terminating subprocess group, preserving finished run evidence',flush=True)
            try:
                os.killpg(proc.pid,signal.SIGINT)
                proc.wait(timeout=30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try: os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError: pass
            snapshot('interrupted; rerun the same stage to resume')
            raise

def claim_lock() -> Path:
    lock=ROOT/'checkpoints/hw4_runner.lock'
    lock.parent.mkdir(parents=True,exist_ok=True)
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        os.write(fd,json.dumps({'pid':os.getpid(),'date':now()}).encode())
        os.close(fd)
    except FileExistsError:
        old=read_json(lock,{})
        pid=old.get('pid')
        alive=False
        if isinstance(pid,int):
            try: os.kill(pid,0); alive=True
            except ProcessLookupError: alive=False
            except PermissionError: alive=True
        if alive:
            raise RuntimeError(f'Another HW4 run process is active (PID {pid}); DO NOT run two trainings on 16GB RAM.')
        print('[lock] stale local runner lock removed:',lock)
        lock.unlink()
        return claim_lock()
    return lock

def run_stage(stage: str) -> None:
    if stage not in STAGES: raise ValueError(stage)
    if not read_json(ROOT/'checkpoints/budget.json'): raise RuntimeError('Run init first')
    if not doctor(strict=stage in ('ablation','stack','loo')):
        raise RuntimeError('Doctor failed; fix dataset/model setup before training')
    if stage in ('ablation','stack','loo') and not feature_verified():
        raise RuntimeError('Feature test not recorded or source changed. Run feature-install and test-feature.')
    prereq={'ablation':'baseline','stack':'ablation','loo':'stack','compression':'loo'}.get(stage)
    if prereq and not completion(prereq)['complete']:
        raise RuntimeError(f'{prereq} is not complete; review and finish it before {stage}.')
    if stage in ('stack','loo','compression') and not selection():
        raise RuntimeError('Select techniques first: python scripts/hw4.py select leaky_relu2 depth_recur')
    lock=claim_lock()
    try:
        if stage=='loo' and len(selection())<=2:
            print('[loo] Reusing identical baseline/single-technique arms as leave-one-out (no retraining).')
            write_json(ROOT/'checkpoints/loo_reuse.json', {
                'selected':list(selection()),'reuses':{name:
                    ('baseline' if len(selection())==1 else (set(selection())-{name}).pop())
                    for name in selection()},'created_at':now()})
            analyze_stage('loo')
            return
        if stage=='compression':
            for _,seed,path in expected_jobs('compression'):
                if not valid_run(path)[0]: raise RuntimeError(f'invalid stack run: {path}')
                out=path/'compress.json'
                if out.is_file() and compression_rows_complete(path):
                    print('[compression] already done:',path)
                    continue
                cmd=[str(python_bin()),'-m','nanolm.compress',str(path),
                     '--bits','8','6','4','--compressors','zlib','lzma','--strides','0','128',
                     '--eval-tokens',str(VAL_TOKENS)]
                log=ROOT/'logs'/f'compression_s{seed}.log'
                run_logged(cmd,f'compress seed {seed}',log,stage)
                if not compression_rows_complete(path):
                    raise RuntimeError('Compression command ran but grid is incomplete: '+str(path))
        else:
            spec=sweep_file(stage)
            if not spec.is_file(): raise RuntimeError('Missing sweep: '+str(spec))
            current=completion(stage)
            if current['complete']:
                print('[run] all runs already complete for',stage)
            else:
                cmd=[str(python_bin()),'-m','nanolm.sweep','--sweep',str(spec),'--reclaim']
                run_logged(cmd,'stage '+stage,ROOT/'logs'/f'{stage}.log',stage)
                if not completion(stage)['complete']:
                    raise RuntimeError('Sweep returned but not all expected results have complete valid evidence. See status.')
        analyze_stage(stage)
        print('[stage complete]',stage,'=>',ROOT/'report/sections'/f'{stage}.md')
        print('REVIEW THIS STAGE before choosing the next one. No later stage starts automatically.')
    finally:
        lock.unlink(missing_ok=True)

def compression_rows_complete(run: Path) -> bool:
    c=read_json(run/'compress.json',{})
    pairs={(r['bits'],r['compressor']) for r in c.get('quant',[])}
    return all((bits,comp) in pairs for bits in (8,6,4) for comp in ('zlib','lzma')) and c.get('eval_tokens')==VAL_TOKENS

def all_runs_for(stage: str) -> list[dict]:
    stages={'baseline':['baseline'], 'ablation':['baseline','ablation'],
            'stack':['baseline','ablation','stack'],
            'loo':['baseline','ablation','stack','loo'],
            'compression':['baseline','ablation','stack','loo']}[stage]
    out=[]
    seen=set()
    for item_stage in stages:
        for name,seed,path in expected_jobs(item_stage):
            good,reason=valid_run(path)
            if good:
                label=name if item_stage!='loo' else name
                # Same actual trained run can appear twice under distinct logical LOO labels.
                key=(item_stage,label,seed)
                if key not in seen:
                    m=read_json(path/'metrics.json')
                    m.update({'name':label,'seed':seed,'run_dir':str(path),
                              'source_stage': item_stage,'inherited_run': item_stage=='loo' and len(selection())<=2})
                    out.append(m)
                    seen.add(key)
    return out

def paired(a: dict[int,float], b: dict[int,float]) -> dict:
    keys=sorted(set(a).intersection(b))
    delta=[b[k]-a[k] for k in keys]
    if len(delta)<2:
        return {'n':len(delta),'paired_delta':float('nan'),'paired_p':float('nan'),
                'seed_deltas':','.join(f'{k}:{b[k]-a[k]:+.5f}' for k in keys)}
    sd=stdev(delta)
    if sd==0:
        p=0.0 if mean(delta)!=0 else 1.0
    else:
        try:
            from scipy.stats import t
            p=float(2*t.sf(abs(mean(delta)/(sd/math.sqrt(len(delta)))),df=len(delta)-1))
        except ImportError:
            p=float('nan')
    return {'n':len(keys),'paired_delta':mean(delta),'paired_p':p,
            'seed_deltas':', '.join(f's{k} {b[k]-a[k]:+.5f}' for k in keys),
            'sign_agree': all(d>0 for d in delta) or all(d<0 for d in delta)}

def aggregate(runs: list[dict]) -> list[dict]:
    groups={}
    for r in runs:
        groups.setdefault(r['name'],[]).append(r)
    b0={int(r['seed']):float(r['val_bpb']) for r in groups.get('baseline',[])}
    rows=[]
    for name,members in groups.items():
        members=sorted(members,key=lambda r:r['seed'])
        values=[float(m['val_bpb']) for m in members]
        b={int(r['seed']):float(r['val_bpb']) for r in members}
        row={'name':name,'n_seeds':len(values),'mean_val_bpb':mean(values),
             'sd_val_bpb':stdev(values) if len(values)>1 else float('nan'),
             'mean_train_min':mean(float(r['train_time_sec'])/60 for r in members),
             'mean_tokens_M':mean(float(r['tokens_seen'])/1e6 for r in members),
             'est_PFLOPs':mean(6.0 * float(r['params']) * float(r['tokens_seen']) / 1e15 for r in members),
             'params':members[0]['params'],
             'max_artifact_MB':max(float(r.get('artifact_bytes',float('nan')))/1e6 for r in members),
             'all_fits_6p5MB':all(r.get('fits_budget') is True for r in members),
             'source_stage': members[0]['source_stage']}
        if name!='baseline': row.update(paired(b0,b))
        rows.append(row)
    return sorted(rows,key=lambda r:r['mean_val_bpb'])

def fnum(v, nd=4) -> str:
    try: return f'{float(v):.{nd}f}' if math.isfinite(float(v)) else 'n/a'
    except (TypeError,ValueError): return 'n/a'

def as_md_table(headers: list[str], data: list[list[str]]) -> str:
    lines=['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']
    lines.extend('| '+' | '.join(str(x).replace('|','/') for x in r)+' |' for r in data)
    return '\n'.join(lines)

def rows_by_name(runs:list[dict]) -> dict[str,dict[int,dict]]:
    out={}
    for r in runs:
        out.setdefault(r['name'],{})[int(r['seed'])]=r
    return out

def writes_csv(p:Path,rows:list[dict]) -> None:
    p.parent.mkdir(parents=True,exist_ok=True)
    if not rows:
        p.write_text('')
        return
    keys=list(dict.fromkeys(k for row in rows for k in row.keys()))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,keys,extrasaction='ignore')
        w.writeheader(); w.writerows(rows)

def native_analysis(stage: str) -> None:
    if stage=='compression': return
    if stage=='loo' and len(selection())<=2:
        print('[analyze] LOO is exact reuse of earlier tested variants; native summary already exists there.')
        return
    roots=[str(stage_root('baseline'))]
    if stage in ('ablation','stack','loo'):
        roots.append(str(stage_root('ablation')))
    if stage in ('stack','loo'):
        roots.append(str(stage_root('stack')))
    if stage=='loo':
        roots.append(str(stage_root('loo')))
    out=ROOT/'analysis'/stage
    out.mkdir(parents=True,exist_ok=True)
    cmd=[str(python_bin()),'-m','nanolm.analyze',*roots,'--metric','val_bpb',
         '--baseline','baseline','--out',str(out)]
    print('[analysis]',shlex.join(cmd),flush=True)
    p=subprocess.run(cmd,cwd=llm_dir(),capture_output=True,text=True)
    (out/'upstream_analyze_stdout.txt').write_text(p.stdout+'\n'+p.stderr)
    if p.returncode:
        raise RuntimeError(f'nanolm.analyze exited {p.returncode}:\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}')
    print(p.stdout[-800:])

def analysis_section(stage: str, summary: list[dict], runs: list[dict]) -> str:
    budget=read_budget()
    cap=budget['cap_sec']
    lines=[f'## {dict(baseline="Task 1 - Three-seed L5 baseline",ablation="Task 2 - Isolated feature ablations",stack="Task 3 - Chosen final stack",loo="Task 3 - Leave-one-out causality",compression="Task 4 - Compressed artifact study")[stage]}',
           '',f'*Verified data at {now()} from run folders, with the same `{cap}`-second training cap and seeds `{list(SEEDS)}`.*','']
    if stage!='compression':
        table=[]
        for row in summary:
            table.append([row['name'], fnum(row['mean_val_bpb']), fnum(row['sd_val_bpb']),str(row['n_seeds']),
                          fnum(row.get('paired_delta')),fnum(row.get('paired_p')),fnum(row['mean_train_min'],1),
                          fnum(row['mean_tokens_M'],2), fnum(row['est_PFLOPs'],3),
                          'yes' if row['all_fits_6p5MB'] else 'no'])
        lines.append(as_md_table(['Arm','Final bpb mean','SD','Seeds','Paired Δ bpb','Paired p (expl.)',
                                  'Train min/run','Tokens (M)','Est. PFLOPs','Int8 fits 6.5MB?'],table))
        by_name=rows_by_name(runs)
        if 'baseline' in by_name:
            baseline=by_name['baseline']
            seed_rows=[]
            for arm, seed_map in by_name.items():
                if arm=='baseline': continue
                seed_rows.append([arm]+[fnum(float(seed_map[seed]['val_bpb'])-
                                    float(baseline[seed]['val_bpb']),5) if seed in seed_map and seed in baseline
                                    else 'n/a' for seed in SEEDS])
            if seed_rows:
                lines += ['', '**Same-seed bpb changes versus L5 baseline** (negative means improvement):', '',
                          as_md_table(['Arm','Δ seed 1337','Δ seed 42','Δ seed 7'],seed_rows),'']
        baseline_sd=next((r['sd_val_bpb'] for r in summary if r['name']=='baseline'),float('nan'))
        lines += ['', 'The main validation endpoint is the first 2,097,152 validation tokens, no sliding window.',
                  f'Baseline seed SD is {fnum(baseline_sd,5)} bpb; roughly twice this is {fnum(2*baseline_sd,5)} bpb. This is a descriptive noise screen, not a confidence interval.',
                  'Estimated PFLOPs use 6 × total parameters × *observed* training tokens; depth recurrence adds execution work not captured by this approximation.',
                  'The three-seed paired t-test has df=2; p-values are exploratory and claims smaller than roughly 2× observed seed SD are unresolved.',
                  'Token throughput/step counts can differ between arms under a wall-clock cap; check them before attributing a difference solely to architecture.', '']
        if stage=='baseline':
            lines += ['**Hypothesis.** The upstream L5 golf-mini recipe can be reproduced on the local machine under the recorded time cap.',
                      '**Budget.** ' + ('The complete official 90-minute cap is configured.' if cap==5400 else
                                      'The reference 90-minute cap was shortened; results are a controlled deadline variant, not a reproduction of the full-budget reference.'),
                      'The official 2,500-step plan has a ceiling of 40,960,000 tokens; actual tokens are taken from `metrics.json`.','']
        elif stage=='ablation':
            lines += ['**Hypotheses.** Test LeakyReLU², depth recurrence, and the new residual_center switch independently, with the *same* baseline, seeds, and budget.',
                      '**Novel feature.** `model.residual_center` removes the per-token feature-axis mean immediately before the residual blocks. It changes no sequence-token dependencies and adds no parameters. The appended causality and switch-effect tests must pass.',
                      '**Interpretation.** A nominal three-seed gain below 2× the observed noise floor remains unresolved. Negative results are valid HW4 evidence.','']
        elif stage=='stack':
            chosen=selection()
            namevals={r['name']:r['mean_val_bpb'] for r in summary}
            baseline=namevals.get('baseline',float('nan'))
            actual=namevals.get('stack',float('nan'))
            expected=baseline+sum(namevals[f]-baseline for f in chosen) if chosen else float('nan')
            lines += [f'**Selected features.** {", ".join(chosen)}.',
                      f'**Additivity test.** Baseline + sum of isolated shifts predicts {fnum(expected)} bpb; measured stack {fnum(actual)} bpb. Difference (actual − additive prediction): {fnum(actual-expected,5)} bpb.',
                      'Stack/baseline comparisons use the same no-sliding bpb metric. Do not claim additive benefits from a result with high seed uncertainty.','']
        elif stage=='loo':
            chosen=selection()
            reuse=len(chosen)<=2
            lines += ['**Leave-one-out status.** ' + ('Exact already-measured isolated ablations are reused because removing one of two chosen techniques leaves the other alone (same config, seed, budget).' if reuse else
                        'Each chosen feature was removed from the stack in a distinct three-seed run.'),
                      'Compare stack to each leave-one-out row at the same seed; the change estimates that feature’s marginal contribution *inside the stack*, not its isolated main effect.','']
        lines.append(f'![{stage} bpb curves](../analysis/{stage}/curves.png)' if (ROOT/'analysis'/stage/'curves.png').is_file() else '')
        if (ROOT/'analysis'/stage/'bars.png').is_file(): lines.append(f'![{stage} summary with errors](../analysis/{stage}/bars.png)')
    else:
        scored=analyze_compression()
        lines += [as_md_table(['Bits','Compressor','Mean bpb','SD','Max total artifact MB','Fits all seeds?','Mean cost Δ bpb'],
                              [[str(r['bits']),r['compressor'],fnum(r['mean_bpb']),fnum(r['sd_bpb']),
                                fnum(r['max_artifact_MB'],3),'yes' if r['fits_all'] else 'no',fnum(r['mean_gap'])]
                               for r in scored]),'']
        eligible=[r for r in scored if r['fits_all']]
        if eligible:
            best=min(eligible,key=lambda x:x['mean_bpb'])
            lines += [f"**Verified leaderboard row (no-sliding):** mean bpb {fnum(best['mean_bpb'])} ± {fnum(best['sd_bpb'])} (3 seeds); worst-seed artifact {fnum(best['max_artifact_MB'],3)} MB including code; format int{best['bits']} + {best['compressor']}; stack sweep `{sweep_file('stack').name}`.", '']
        else:
            lines += ['**No eligible common quantization setting meets 6.5 MB on all three seeds.** The model cannot be submitted as a valid golf entry in its current form.', '']
        lines += ['Quantization cost is compared with floating-point no-sliding bpb on the same validation token window. A floating-point stride-128 result is *not* a measured quantized/sliding score.',
                  'Size limit uses **decimal MB**: model bytes plus model-defining source code bytes; the compressor tool alone reports only the model blob.',
                  '![Compression size versus bpb](../analysis/compression/quant_size_vs_bpb.png)']
    return '\n'.join(line for line in lines if line is not None)+'\n'

def analyze_compression() -> list[dict]:
    rows=[]
    seeds={}
    for _,seed,path in expected_jobs('compression'):
        m=read_json(path/'metrics.json')
        comp=read_json(path/'compress.json')
        if not m or not comp:
            raise RuntimeError('Missing compression evidence: '+str(path))
        code=int(m.get('code_bytes',0))
        if code<=0:
            raise RuntimeError('code_bytes absent; cannot audit 6.5MB budget')
        current={}
        for item in comp.get('quant',[]):
            k=(int(item['bits']),item['compressor'])
            model_bytes=int(item['bytes']); total=model_bytes+code
            row={'seed':seed,'bits':k[0],'compressor':k[1],
                 'model_bytes':model_bytes,'code_bytes':code,'artifact_bytes':total,
                 'artifact_MB':total/1e6,'fits_budget':total<=SIZE_LIMIT,
                 'quant_bpb':float(item['bpb']),'float_bpb':float(m['val_bpb']),
                 'gap_bpb':float(item['bpb'])-float(m['val_bpb']),
                 'eval_tokens':comp['eval_tokens'],'run_dir':str(path)}
            rows.append(row)
            current[k]=row
        seeds[seed]=current
    groups={}
    for r in rows:
        groups.setdefault((r['bits'],r['compressor']),[]).append(r)
    summary=[]
    for (bits,compressor),items in groups.items():
        b=[x['quant_bpb'] for x in items]
        summary.append({'bits':bits,'compressor':compressor,'n_seeds':len(b),
                        'mean_bpb':mean(b),'sd_bpb':stdev(b) if len(b)>1 else float('nan'),
                        'max_artifact_MB':max(r['artifact_MB'] for r in items),
                        'fits_all':len(b)==3 and all(r['fits_budget'] for r in items),
                        'mean_gap':mean(r['gap_bpb'] for r in items)})
    out=ROOT/'analysis/compression'
    out.mkdir(parents=True,exist_ok=True)
    writes_csv(out/'quant_artifact_grid_per_seed.csv',rows)
    summary.sort(key=lambda x:(x['mean_bpb'],x['max_artifact_MB']))
    writes_csv(out/'quant_summary.csv',summary)
    plot_compression(summary)
    eligible=[r for r in summary if r['fits_all']]
    if eligible:
        b=min(eligible,key=lambda r:r['mean_bpb'])
        leaderboard={'val_bpb_mean':b['mean_bpb'],'val_bpb_sd':b['sd_bpb'],'n_seeds':3,
                     'artifact_size_max_MB':b['max_artifact_MB'],'bits':b['bits'],
                     'compressor':b['compressor'],'config_file':str(sweep_file('stack')),
                     'eval_protocol':'2,097,152 validation tokens; no sliding; quantized round trip',
                     'note':'artifact bytes includes source code; worst seed size reported'}
        write_json(out/'leaderboard.json',leaderboard)
        writes_csv(out/'leaderboard.csv',[leaderboard])
    return summary

def plot_compression(rows: list[dict]) -> None:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(7.3,4.6))
        for compressor in ('zlib','lzma'):
            cells=[r for r in rows if r['compressor']==compressor]
            ax.plot([r['max_artifact_MB'] for r in cells],[r['mean_bpb'] for r in cells],
                    marker='o',label=compressor)
            for r in cells:
                ax.annotate(f"int{r['bits']}",(r['max_artifact_MB'],r['mean_bpb']),
                            xytext=(4,4),textcoords='offset points',fontsize=8)
        ax.axvline(6.5,linestyle='--',color='gray',label='6.5 MB limit')
        ax.set_xlabel('Max compressed model + code size across 3 seeds (decimal MB)')
        ax.set_ylabel('Mean quantized validation bpb (lower is better)')
        ax.legend();ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(ROOT/'analysis/compression/quant_size_vs_bpb.png',dpi=150)
        plt.close(fig)
    except ImportError:
        print('[plot] matplotlib unavailable; compression CSV still generated')

def report_assemble() -> None:
    budget=read_json(ROOT/'checkpoints/budget.json',{})
    lines=['# HW4 — Parameter Golf on an Apple Silicon laptop','',
           '**Live research report: cumulative, evidence-backed sections (NOT submission-ready until all tasks pass review).**','',
           f'Reference: {UPSTREAM_URL}',
           f'Budget mode: {budget.get("mode","not initialized")}; training cap {budget.get("cap_sec","?")} seconds per configuration,',
           'maximum 2,500 optimizer steps × 16,384 tokens = 40,960,000 sampled tokens.','',
           '## Question and hypothesis','',
           'Can matched-budget architecture changes and post-training compression improve validation bpb '
           'while meeting a 6.5 MB compressed model-plus-code limit? We test each intervention '
           'independently with three paired seeds and preserve negative results.','',
           '## Setup','',
           'FineWeb SentencePiece-1024; the upstream L5 6×384 GPT baseline; 3 seeds (1337, 42, 7); '
           'MPS/FP32, sequential train shards, separate validation shards; first 2,097,152 validation tokens. '
           'Compute is approximated as 6 × total parameters × observed sampled tokens and is not GPU-measured.',
           'Periodic validation uses fewer tokens than final evaluation; curves must not be numerically substituted for final bpb.','',
           '## Results and stage-by-stage analysis','']
    for stage in STAGES:
        path=ROOT/'report/sections'/f'{stage}.md'
        if path.is_file():
            lines.append(path.read_text())
        else:
            lines.append(f'> Pending stage: {stage}. No results are implied.\n')
    lines += ['## Conclusion and limitations','',
              'Only completed experiments and validated artifacts count. Small improvements require ' 
              'uncertainty checks. The three seeds share a fixed sequential FineWeb shard order, so this does not '
              'capture variance in data order. Wall-clock capped arms may process different numbers of tokens. '
              'Model selection on validation may overfit selection. The compression leaderboard must pass the 6.5 MB '
              'total artifact check; quantization and sliding metrics must not be conflated.','',
              '## What we learned that we did not expect','',
              'To be written from the completed experimental record, not before results exist.','',
              '## Reproducibility','',
              'The project stores sweep YAMLs, full resolved configs, git/dirtiness metadata, logs, metrics, '
              'the new `residual_center` source patch and its causality test, plotting code and stage analysis. '
              'The run metadata is the training-time source record; later Git commits must not be presented '
              'as identical to the original runtime environment. Checkpoints and raw datasets are local only.','']
    path=ROOT/'report/HW4_Working_Report.md'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text('\n'.join(lines))
    print('[report] updated',path)

def analyze_stage(stage: str) -> None:
    if stage not in STAGES: raise ValueError(stage)
    check=completion(stage)
    if not check['complete']:
        raise RuntimeError(f'Stage {stage} incomplete ({check["n_done"]}/{check["n_total"]}); report is not finalized.')
    if stage=='compression':
        summary=analyze_compression();runs=all_runs_for(stage)
    else:
        native_analysis(stage)
        runs=all_runs_for(stage)
        summary=aggregate(runs)
        writes_csv(ROOT/'analysis'/stage/'summary_per_config.csv',summary)
        writes_csv(ROOT/'analysis'/stage/'run_manifest.csv',
                   [{k:r.get(k) for k in ('name','seed','run_dir','val_bpb','quant_val_bpb','tokens_seen',
                                           'train_time_sec','params','artifact_bytes','fits_budget','source_stage')}
                    for r in runs])
    text=analysis_section(stage,summary,runs)
    section=ROOT/'report/sections'/f'{stage}.md'
    section.parent.mkdir(parents=True,exist_ok=True)
    section.write_text(text)
    report_assemble()
    write_json(ROOT/'checkpoints'/f'{stage}_complete.json',{'stage':stage,'time':now(),'count':check['n_done'],
               'review_required_before_next_stage': True})
    reviewer_zip(stage)

def reviewer_zip(stage: str|None=None, include_logs=False):
    outfile=(ROOT/'handoff'/f'HW4_{stage}_Evidence.zip' if stage else ROOT/'handoff/HW4_All_Research_Evidence.zip')
    outfile.parent.mkdir(parents=True,exist_ok=True)
    written=set()
    allowed_ext={'.yaml','.yml','.json','.jsonl','.csv','.md','.txt','.png','.py','.log'}
    with zipfile.ZipFile(outfile,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for dirname in ('configs','scripts','docs','analysis','report','checkpoints'):
            for file in (ROOT/dirname).rglob('*'):
                if not file.is_file() or file.suffix not in allowed_ext or file.name.endswith('.lock'): continue
                dest=str(file.relative_to(ROOT))
                if dest not in written: z.write(file,dest);written.add(dest)
        if (ROOT/'README.md').is_file(): z.write(ROOT/'README.md','README.md')
        for mf in (ROOT/'outputs').rglob('metrics.json'):
            run=mf.parent
            for filename in ('metrics.json','meta.json','config.yaml','train_log.jsonl','eval_log.jsonl',
                             'sample.txt','compress.json'):
                f=run/filename
                if f.is_file():
                    dest=str(f.relative_to(ROOT))
                    if dest not in written: z.write(f,dest);written.add(dest)
            if include_logs:
                f=run/'stdout.log'
                if f.is_file() and f.stat().st_size<=5_000_000:
                    dest=str(f.relative_to(ROOT))
                    if dest not in written: z.write(f,dest);written.add(dest)
        if include_logs:
            for f in (ROOT/'logs').glob('*.log'):
                if f.stat().st_size<=5_000_000:
                    dest=str(f.relative_to(ROOT))
                    if dest not in written: z.write(f,dest);written.add(dest)
        # Archivable exact feature sources, not the upstream library as a dependency.
        p=llm_dir()/'nanolm'
        if (ROOT/'checkpoints/feature_verified.json').is_file():
            for name in ('config.py','models/gpt.py','tests/test_nanolm.py'):
                f=p/name
                if f.is_file(): z.write(f,'upstream_feature_source/'+name)
        z.writestr('EVIDENCE_README.txt',
            'HW4 source configs and verified run evidence. Model checkpoints, datasets, caches and '\
            'raw pretrained weights intentionally excluded. Stage review gates are recorded in checkpoints/.\n')
    print(f'[evidence] {outfile} ({outfile.stat().st_size/1e6:.2f} MB)')

def show_plan() -> None:
    budget=read_json(ROOT/'checkpoints/budget.json',{})
    cap=budget.get('cap_sec',OFFICIAL_CAP)
    print('HW4 plan: original upstream L5 6 x 384, 16,384 tokens/step, 2500 max steps')
    print('Mode:',budget.get('mode','not initialized'),'| cap sec:',cap,'| max model bytes plus code:',SIZE_LIMIT)
    print('Three paired seeds:',SEEDS, '| One training process at a time on MPS/FP32')
    print('1 baseline: 3 runs | expected training-cap total up to %.1fh' % (3*cap/3600))
    print('2 ablation: 3 isolated techniques x 3 seeds = 9 runs | up to %.1fh' % (9*cap/3600))
    print('   leaky_relu2, depth_recur, novel residual_center (causality test mandatory)')
    print('3 stack: 3 runs | up to %.1fh' % (3*cap/3600))
    print('4 leave-one-out: free reuse for <=2 selected features; otherwise 9 new runs')
    print('5 compression: 3 existing stack checkpoints, 6 quantization/compressor settings per seed')
    print('Training-cap budget for 15 runs up to %.1fh (plus evaluation/compression/setup).' % (15*cap/3600))
    print('The launch script NEVER automatically starts the next stage.')

def main() -> None:
    parser=argparse.ArgumentParser(description='Review-gated HW4 Parameter Golf research runner')
    sub=parser.add_subparsers(dest='command',required=True)
    cap=sub.add_parser('init',help='Create fixed budget and stage sweep configs');cap.add_argument('--cap-sec',type=int,default=5400)
    sub.add_parser('doctor');sub.add_parser('plan');sub.add_parser('status');sub.add_parser('test-feature')
    sub.add_parser('feature-install',help='Patch professor source (with backups); run tests')
    run=sub.add_parser('run',help='Explicitly run one stage, never run everything')
    run.add_argument('stage',choices=STAGES)
    analyze=sub.add_parser('analyze',help='Analyze a finished stage without rerunning training')
    analyze.add_argument('stage',choices=STAGES)
    choose=sub.add_parser('select',help='Choose final-stack features after isolated ablations')
    choose.add_argument('features',nargs='+',choices=list(TECHNIQUES))
    p=sub.add_parser('package',help='Create ZIP of evidence (no checkpoints/datasets)')
    p.add_argument('--stage',choices=STAGES,default=None)
    p.add_argument('--include-logs',action='store_true')
    sub.add_parser('report')
    sub.add_parser('bench',help='Run upstream 13-step speed/memory benchmark; not training')
    args=parser.parse_args()
    if args.command=='init': init(args.cap_sec)
    elif args.command=='doctor':
        if not doctor(): sys.exit(2)
    elif args.command=='plan': show_plan()
    elif args.command=='status': status()
    elif args.command=='feature-install':
        from install_original_feature import install
        install(llm_dir())
        test_feature()
    elif args.command=='test-feature': test_feature()
    elif args.command=='run': run_stage(args.stage)
    elif args.command=='analyze': analyze_stage(args.stage)
    elif args.command=='select': select_features(args.features)
    elif args.command=='package': reviewer_zip(args.stage,args.include_logs)
    elif args.command=='report': report_assemble()
    elif args.command=='bench':
        budget=read_budget()
        cmd=[str(python_bin()),'-m','nanolm.bench','-c',str(base_config()),
             f'train.max_time_sec={budget["cap_sec"]}', 'device=mps','precision=fp32']
        run_logged(cmd,'speed/memory benchmark',ROOT/'logs/benchmark.log','preflight')

if __name__=='__main__':
    try: main()
    except KeyboardInterrupt:
        print('Interrupted. Completed runs are preserved; rerun the same stage to resume.',file=sys.stderr)
        sys.exit(130)
    except Exception as ex:
        print(f'[HW4 ERROR] {ex}',file=sys.stderr)
        sys.exit(2)
