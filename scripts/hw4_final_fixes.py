#!/usr/bin/env python3
"""HW4 corrected-cohort Task 4: NanoLM grid, verified binary + sliding, audit/report.
Does not train, mutate checkpoints, or mix original and corrected cohorts.
"""
from __future__ import annotations
import argparse, csv, datetime as dt, hashlib, json, os, statistics, subprocess, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COR = ROOT / 'HW4_Iteration_02_Results'
DEST = COR / 'corrected_compression_review'
ART = COR / 'artifacts'
LOG = DEST / 'logs'
SEEDS = (1337,42,7)
BITS = (8,6,4)
COMPRESSORS=('zlib','lzma')
MAX_BYTES=6_500_000
TKN=2_097_152
EXPECTED_STEPS=1350
EXPECTED_TOKENS=22_118_400
DEFAULT_NANO='/Users/mohit/LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm'


def nano(): return Path(os.environ.get('NANOLM_DIR',DEFAULT_NANO)).expanduser().resolve()
def pybin(): return os.environ.get('NANOLM_PYTHON',str(nano()/'.venv/bin/python'))
def sj(p): return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''):h.update(c)
    return h.hexdigest()
def savejson(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
    os.replace(t,p)
def run_dir(seed):return COR/'outputs/sweeps/hw4_corrective_1350_stack'/f'stack_s{seed}'
def orig_run(seed):return ROOT/'outputs/sweeps/hw4_03_stack'/f'stack_s{seed}'
def verified_json(seed):return ART/f'corrective_stack_s{seed}_int8_zlib_verified.json'
def verified_bin(seed):return ART/f'corrective_stack_s{seed}_int8_zlib.bin'
def code_snapshot():return COR/'provenance/source_snapshot.json'
def conservative_code_bytes():
    j=sj(code_snapshot())
    return sum(v['bytes'] for rel,v in j['files'].items() if rel.endswith('.py'))
def needed_files():
    paths={}
    for seed in SEEDS:
        r=run_dir(seed)
        for f in ('model.pt','metrics.json','config.yaml','train_log.jsonl'):
            p=r/f
            if not p.is_file():raise RuntimeError(f'Missing {p}. These must be present on your Mac.')
        m=sj(r/'metrics.json')
        if int(m.get('steps',-1))!=EXPECTED_STEPS or int(m.get('tokens_seen',-1))!=EXPECTED_TOKENS:
            raise RuntimeError(f'Seed {seed} not 1350-step/22.1184M token matched stack')
        if int(m.get('val_tokens',-1))!=TKN:raise RuntimeError(f'Seed {seed}: wrong val_tokens')
        paths[seed]=r
    return paths


def doctor():
    if not code_snapshot().is_file():raise RuntimeError('Missing source snapshot. Run original corrective test/evidence step first.')
    snap=sj(code_snapshot())
    for rel, info in snap['files'].items():
        p=nano()/rel
        if not p.is_file(): raise RuntimeError('Missing NanoLM source '+str(p))
        if sha(p)!=info['sha256']:
            raise RuntimeError('SOURCE DRIFT: '+rel+' differs from tested HW4 source. No results will run/mix.')
    if not (COR/'provenance/pytest_feature.log').is_file():raise RuntimeError('Missing saved pytest log')
    dirs=needed_files()
    for seed,r in dirs.items():
        cfg=(r/'config.yaml').read_text()
        if 'residual_center: true' not in cfg or 'mlp: leaky_relu2' not in cfg:
            raise RuntimeError(f'Seed {seed} not the two-feature stack')
    if not (nano()/'nanolm/compress.py').is_file():raise RuntimeError('Missing NanoLM compress module')
    if not (ROOT/'scripts/verify_quant_sliding.py').is_file():
        raise RuntimeError('Missing older scripts/verify_quant_sliding.py. Install HW4_Iteration_02_Tools.zip first.')
    print('PASS: 3 matched 1350-step stack checkpoints, 2M-val protocol, source hashes and pytest log.')
    for seed,r in dirs.items():print(' ',seed,'checkpoint',r/'model.pt','sha256',sha(r/'model.pt')[:16]+'...')
    print('NanoLM interpreter:',pybin())
    return dirs


def logrun(cmd,log,cwd):
    LOG.mkdir(parents=True,exist_ok=True)
    print('\nRUN:', ' '.join(map(str,cmd)),flush=True)
    print('Log:',log,flush=True)
    with log.open('w') as out:
        out.write('Command: '+' '.join(map(str,cmd))+'\n'+
                  'Start: '+dt.datetime.now().astimezone().isoformat()+'\n\n')
        out.flush()
        proc=subprocess.Popen(cmd,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        assert proc.stdout
        for line in proc.stdout:
            out.write(line);out.flush()
            print(line,end='',flush=True)
        rc=proc.wait()
        out.write('\nRETURN_CODE: '+str(rc)+'\n')
    if rc:raise RuntimeError('Command failed; do not continue. Inspect '+str(log))


def valid_grid(seed):
    p=run_dir(seed)/'compress.json'
    if not p.exists():return False
    try:
        a=sj(p)
        if int(a['eval_tokens'])!=TKN or int(a['eval_seq_len'])!=512:return False
        strides={int(x['stride']) for x in a['stride']}
        pairs={(int(x['bits']),x['compressor']) for x in a['quant']}
        return {0,128}.issubset(strides) and {(b,c) for b in BITS for c in COMPRESSORS}.issubset(pairs)
    except (ValueError,KeyError,TypeError):return False


def valid_verified(seed):
    p=verified_json(seed);b=verified_bin(seed)
    if not(p.is_file() and b.is_file()):return False
    try:
        x=sj(p)
        return (x.get('source')=='corrective' and int(x.get('seed',-1))==seed and
                int(x.get('bits',-1))==8 and x.get('compressor')=='zlib' and
                int(x.get('total_artifact_bytes',10**10))<=MAX_BYTES and
                int(x.get('sliding_scored_tokens',0))==TKN and
                int(x.get('no_sliding_scored_tokens',0))==TKN and
                x.get('roundtrip_decode_verified') is True and
                x.get('sha256')==sha(b) and x.get('checkpoint_sha256')==sha(run_dir(seed)/'model.pt') and
                int(x.get('model_bytes',0))==b.stat().st_size)
    except (OSError,TypeError,ValueError):return False


def grid_one(seed,force=False):
    run=run_dir(seed)
    if valid_grid(seed) and not force:
        LOG.mkdir(parents=True,exist_ok=True)
        lp=LOG/f'corrected_grid_s{seed}.log'
        if not lp.is_file(): lp.write_text('Adopted previously complete corrected NanoLM compression grid; original command log unavailable.\n')
        print('SKIP completed NanoLM 6-cell grid:',seed)
        return
    old=run/'compress.json'
    if old.exists():
        back=DEST/'backup_compress'/f'seed_{seed}_compress_before_final.json'
        back.parent.mkdir(parents=True,exist_ok=True)
        if not back.exists():back.write_bytes(old.read_bytes())
        old.unlink()
    cmd=[pybin(),'-m','nanolm.compress',str(run),'--bits','8','6','4',
         '--compressors','zlib','lzma','--strides','0','128',
         '--eval-tokens',str(TKN),'--device','mps']
    logrun(cmd,LOG/f'corrected_grid_s{seed}.log',nano())
    if not valid_grid(seed):raise RuntimeError('NanoLM grid incomplete for seed '+str(seed))


def verify_one(seed,force=False):
    if valid_verified(seed) and not force:
        LOG.mkdir(parents=True,exist_ok=True)
        lp=LOG/f'corrected_roundtrip_sliding_s{seed}.log'
        if not lp.is_file(): lp.write_text('Adopted previously verified corrected on-disk binary; original command log unavailable.\n')
        print('SKIP already-verified int8+zlib + quant sliding:',seed)
        return
    cmd=[pybin(),str(ROOT/'scripts/verify_quant_sliding.py'),
         '--source','corrective','--seed',str(seed),'--bits','8',
         '--compressor','zlib','--stride','128','--eval-tokens',str(TKN)]
    logrun(cmd,LOG/f'corrected_roundtrip_sliding_s{seed}.log',ROOT)
    if not valid_verified(seed):raise RuntimeError('Roundtrip quant sliding evidence failed for seed '+str(seed))


def add_data_hashes():
    train=sorted((nano()/'data/golf/fineweb10B_sp1024').glob('*_train_*.bin'))
    val=sorted((nano()/'data/golf/fineweb10B_sp1024').glob('*_val_*.bin'))
    if not train or not val:raise RuntimeError('Missing FineWeb shard files')
    if {p.resolve() for p in train}&{p.resolve() for p in val}:
        raise RuntimeError('Train-val shard filename overlap')
    allfiles=train+val+[nano()/'data/golf/tokenizers/fineweb_1024_bpe.model']
    rec=[]
    for p in allfiles:
        if not p.is_file():raise RuntimeError('Missing dataset/tokenizer: '+str(p))
        rec.append({'relative_path':str(p.relative_to(nano())),'bytes':p.stat().st_size,'sha256':sha(p),
                    'role':'train' if p in train else ('validation' if p in val else 'tokenizer')})
    savejson(DEST/'dataset_manifest.json',{'hashed_at':dt.datetime.now().astimezone().isoformat(),
             'first_validation_tokens_scored':TKN,'validation_tokens_in_shards':sum(p.stat().st_size for p in val)//2,
             'train_tokens_in_shards':sum(p.stat().st_size for p in train)//2,'files':rec})
    # Save exact instructions to reproduce source and exact commands.
    (DEST/'source_diff.patch').write_text(subprocess.run(['git','diff','--','nanolm/config.py',
          'nanolm/models/gpt.py','nanolm/tests/test_nanolm.py'],cwd=nano(),capture_output=True,
          text=True).stdout)
    print('Dataset and tokenizer SHA256 manifest saved:',DEST/'dataset_manifest.json')


def collect_rows():
    rows=[]; floatrows=[]
    for seed in SEEDS:
        if not valid_grid(seed) or not valid_verified(seed):
            raise RuntimeError('Seed '+str(seed)+' missing grid or verified artifact; run first.')
        grid=sj(run_dir(seed)/'compress.json')
        v=sj(verified_json(seed))
        stride={int(x['stride']):x for x in grid['stride']}
        fr={'seed':seed,'float_bpb_no_slide':float(stride[0]['bpb']),
             'float_bpb_sliding_128':float(stride[128]['bpb']),
             'int8_zlib_quant_bpb_no_slide':float(v['no_sliding_bpb']),
             'int8_zlib_quant_bpb_sliding_128':float(v['sliding_bpb'])}
        floatrows.append(fr)
        for q in grid['quant']:
            if int(q['bits']) not in BITS or q['compressor'] not in COMPRESSORS:continue
            total=int(q['bytes'])+int(v['code_bytes'])
            strict_total=int(q['bytes'])+conservative_code_bytes()
            rows.append({'seed':seed,'bits':int(q['bits']),'compressor':q['compressor'],
                'model_bytes':int(q['bytes']),'code_bytes':int(v['code_bytes']),
                'artifact_bytes':total,'artifact_MB':total/1e6,
                'all_source_code_bytes':conservative_code_bytes(), 'conservative_artifact_bytes':strict_total,
                'conservative_artifact_MB':strict_total/1e6,
                'fits_conservative_6_5_MB':strict_total<=MAX_BYTES,
                'float_bpb_no_slide':fr['float_bpb_no_slide'],
                'quant_bpb_no_slide':float(q['bpb']),
                'quant_cost_bpb':float(q['bpb'])-fr['float_bpb_no_slide'],
                'fits_6_5_MB':total<=MAX_BYTES,
                'source':'corrective_1350_step_NanoLM_compress'})
        grid_row=next(x for x in grid['quant'] if x['bits']==8 and x['compressor']=='zlib')
        # End-to-end artifact rerun should reproduce the upstream NanoLM quant score.
        if abs(float(grid_row['bpb'])-float(v['no_sliding_bpb']))>1e-4:
            raise RuntimeError(f'Quant score mismatch for seed {seed}. Diagnose before reporting.')
        if grid_row['bytes']!=v['model_bytes']:
            raise RuntimeError(f'Artifact bytes differ between upstream CLI and on-disk export for seed {seed}.')
    return rows,floatrows


def mean_sd(vals):return (statistics.mean(vals),statistics.stdev(vals))
def analysis():
    rows,fr=collect_rows()
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/'quant_grid_per_seed.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    groups=[]
    for b in BITS:
        for c in COMPRESSORS:
            g=[x for x in rows if x['bits']==b and x['compressor']==c]
            mu,sd=mean_sd([x['quant_bpb_no_slide'] for x in g])
            cost,costsd=mean_sd([x['quant_cost_bpb'] for x in g])
            groups.append({'bits':b,'compressor':c,'n':len(g),
                'mean_bpb':mu,'sd_bpb':sd,'mean_quant_cost_bpb':cost,'sd_quant_cost_bpb':costsd,
                'max_artifact_bytes':max(x['artifact_bytes'] for x in g),
                'max_artifact_MB':max(x['artifact_MB'] for x in g),
                'all_fit_limit':all(x['fits_6_5_MB'] for x in g),
                'max_conservative_artifact_MB':max(x['conservative_artifact_MB'] for x in g),
                'conservative_all_fit_limit':all(x['fits_conservative_6_5_MB'] for x in g)})
    with (DEST/'quant_grid_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(groups[0]));w.writeheader();w.writerows(groups)
    int8_slide_mu,int8_slide_sd=mean_sd([x['int8_zlib_quant_bpb_sliding_128'] for x in fr])
    float_mu,float_sd=mean_sd([x['float_bpb_no_slide'] for x in fr])
    rows_s=['# HW4 Task 4 — corrected 1,350-step final stack','',
       '**Cohort:** 1,350 steps × 16,384 train tokens per step; seeds 1337, 42, 7; M4 MPS fp32.',
       '**Validation:** first 2,097,152 tokens, 512-token sequence, identical shards and scorer.',
       '**Provenance:** generated from saved corrected model.pt checkpoints only; original 30-minute cohort excluded.','',
       '## Full quantization/compressor grid', '',
       '| Bits | Compressor | Quant bpb (mean ± sample SD) | Mean quantization cost (bpb) | Worst model + code MB | Fits 6.5 MB? |',
       '|---:|---|---:|---:|---:|:---:|']
    for g in groups:
        rows_s.append(f"| {g['bits']} | {g['compressor']} | {g['mean_bpb']:.6f} ± {g['sd_bpb']:.6f} | {g['mean_quant_cost_bpb']:+.6f} | {g['max_artifact_MB']:.6f} | {'Yes' if g['all_fit_limit'] else 'NO'} |")
    rows_s+=['','Lossless compressors cannot change bpb for the *same* dequantized weights; they can change bytes. The upstream `nanolm.compress` command computes the grid by reloading quantized weights before no-sliding scoring.','',
             f"**Conservative code-size check:** counting every Python source in the tested source manifest ({conservative_code_bytes():,} bytes, rather than only model and quantization code), the worst int8+zlib artifact is {next(g for g in groups if g['bits']==8 and g['compressor']=='zlib')['max_conservative_artifact_MB']:.6f} MB.", '',
             '## Sliding evaluation — verified int8+zlib binaries', '',
             '| Seed | Float no sliding | Float sliding @128 | Quantized no sliding | Quantized sliding @128 | Blob bytes | SHA-256 prefix |',
             '|---:|---:|---:|---:|---:|---:|---|']
    for x in fr:
        v=sj(verified_json(x['seed']))
        rows_s.append(f"| {x['seed']} | {x['float_bpb_no_slide']:.6f} | {x['float_bpb_sliding_128']:.6f} | {x['int8_zlib_quant_bpb_no_slide']:.6f} | {x['int8_zlib_quant_bpb_sliding_128']:.6f} | {v['model_bytes']:,} | `{v['sha256'][:16]}` |")
    int8z=next(x for x in groups if x['bits']==8 and x['compressor']=='zlib')
    rows_s+=['',f"**Corrected-cohort leaderboard, no sliding:** {int8z['mean_bpb']:.6f} ± {int8z['sd_bpb']:.6f} bpb, largest model+code {int8z['max_artifact_MB']:.6f} decimal MB, `HW4_Iteration_02_Results/sweeps/stack.yaml`.",
             f"**Corrected-cohort leaderboard, sliding@128 (int8+zlib):** {int8_slide_mu:.6f} ± {int8_slide_sd:.6f} bpb; same quantized model blobs.",
             '', '## Study interpretation and limitations','',
             '- The corrected equal-step architecture comparison is the valid study; the original 30-minute pilot was confounded by variable token throughput.',
             '- LeakyReLU² improved all three matched seeds; `residual_center` returned a null/mixed-sign result.',
             '- Both pilot feature choice and corrected model selection inspected this validation set; do not describe the final leaderboard score as an untouched test set.',
             '- Depth recurrence was evaluated only in the confounded pilot, not within this matched cohort; do not assert it was inferior.',
             '- The original 30-minute seed-7 1.672117 sliding result belongs only to the pilot and must not be used as the corrected score.',
             '- The 1,350-step baseline stays within L5 maximum compute but is **not** a full 2,500-step L5 reproduction.',
             '- Quantized sliding bpb is measured *after decoding exact on-disk compressed bytes* and reloading into NanoLM; it is not measured directly on an entropy-coded bitstream.',
             '- Three seeds are exploratory; avoid unsupported claims of statistical significance.',
             '', '## Reproduction commands', '', '```bash',
             '# From /Users/mohit/LLM-from-scratch-HW4 with the pre-existing NanoLM .venv activated',
             'python scripts/hw4_final_fixes.py doctor',
             'python scripts/hw4_final_fixes.py run',
             'python scripts/hw4_final_fixes.py report',
             'python scripts/hw4_final_fixes.py package', '```', '',
             '## Matched architecture comparison', '',
             'See `HW4_Iteration_02_Results/analysis/matched_comparison.md` for baseline, LeakyReLU², residual_center and stack paired differences.','']
    (DEST/'HW4_Task4_Corrected_Results.md').write_text('\n'.join(rows_s))
    savejson(DEST/'corrected_leaderboard.json',{
        'cohort':'hw4_corrective_1350','n_seeds':3,'seeds':list(SEEDS),
        'bits':8,'compressor':'zlib','no_sliding_mean_bpb':int8z['mean_bpb'],
        'no_sliding_sd_bpb':int8z['sd_bpb'],
        'quantized_sliding_128_mean_bpb':int8_slide_mu,
        'quantized_sliding_128_sd_bpb':int8_slide_sd,
        'worst_seed_artifact_MB_decimal':int8z['max_artifact_MB'],
        'worst_seed_artifact_bytes':int8z['max_artifact_bytes'],
        'configuration':'HW4_Iteration_02_Results/sweeps/stack.yaml',
        'notes':'Do not combine with original 30-minute cohort. All three seeds 1350 steps.'})
    print('WROTE corrected 6-cell grid, verified sliding table, leaderboard, and analysis:',DEST)
    return rows,fr


def pack():
    analysis()
    out=DEST/'HW4_Corrected_Task4_Reviewer_Evidence.zip'
    candidates=[DEST/'HW4_Task4_Corrected_Results.md',DEST/'quant_grid_per_seed.csv',DEST/'quant_grid_summary.csv',
      DEST/'corrected_leaderboard.json',DEST/'dataset_manifest.json',DEST/'source_diff.patch',
      COR/'analysis/matched_comparison.md',COR/'provenance/pytest_feature.log',
      COR/'provenance/source_snapshot.json',COR/'provenance/protocol.json',
      ROOT/'scripts/hw4_final_fixes.py',ROOT/'scripts/verify_quant_sliding.py',
      ROOT/'docs/HW4_Final_Fixes_README.md',
      ROOT/'tests/test_final_fixes_offline.py']
    candidates+=list((COR/'provenance/source_snapshot').glob('*.py'))
    for seed in SEEDS:
        r=run_dir(seed)
        candidates += [r/'metrics.json',r/'config.yaml',r/'compress.json',verified_json(seed),verified_bin(seed),
              LOG/f'corrected_grid_s{seed}.log',LOG/f'corrected_roundtrip_sliding_s{seed}.log']
    missing=[str(p) for p in candidates if not p.is_file()]
    if missing:raise RuntimeError('Evidence missing: '+', '.join(missing))
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in candidates:
            rel=p.relative_to(ROOT)
            z.write(p,rel.as_posix())
    print('PACKAGED:',out, 'bytes:',out.stat().st_size)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('doctor','run','report','package','status','data'))
    ap.add_argument('--seed',type=int,choices=SEEDS,help='run a single seed; by default all three sequentially')
    ap.add_argument('--force',action='store_true',help='re-evaluate even when completed records exist')
    args=ap.parse_args()
    if args.action=='status':
        for seed in SEEDS:
            print(f'seed {seed}: checkpoint={ (run_dir(seed)/"model.pt").exists() } '
                  f'grid={valid_grid(seed)} verified_binary={valid_verified(seed)}')
        return
    if args.action in ('doctor','run','data'):
        doctor()
    if args.action=='doctor':return
    if args.action=='data':add_data_hashes();return
    if args.action=='run':
        for seed in ([args.seed] if args.seed else SEEDS):
            print('\n======== corrected final stack seed',seed,'========',flush=True)
            grid_one(seed,args.force)
            verify_one(seed,args.force)
        if all(valid_grid(seed) and valid_verified(seed) for seed in SEEDS):
            add_data_hashes()
            analysis()
        return
    if args.action=='report':
        analysis()
        return
    if args.action=='package':
        if not (DEST/'dataset_manifest.json').is_file():
            doctor();add_data_hashes()
        pack()

if __name__=='__main__':
    try:main()
    except (RuntimeError,ValueError,OSError,KeyError) as e:
        print('\nSTOP:',e,file=sys.stderr)
        sys.exit(2)
