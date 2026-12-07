#!/usr/bin/env python3
"""Independently verify a real saved int8+zlib artifact and score 2M-val sliding bpb.

Uses the professor's quant/export/decompress/model/evaluator functions. The compressed
blob is written to disk, re-read, SHA256 checked and reloaded before evaluation.
No training. Does NOT alter an existing run's metrics or compress.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

DIR = Path(__file__).resolve().parents[1]
EVIDENCE = DIR/'HW4_Iteration_02_Results'
NANOLM = Path(os.environ.get('NANOLM_DIR','/Users/mohit/LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm'))
SEEDS = (1337,42,7)
VAL_TOKENS=2_097_152


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',choices=('original','corrective'), default='original')
    ap.add_argument('--seed',type=int,choices=SEEDS,default=7)
    ap.add_argument('--bits',type=int,choices=(8,6),default=8)
    ap.add_argument('--compressor',choices=('zlib','lzma'),default='zlib')
    ap.add_argument('--stride',type=int,default=128)
    ap.add_argument('--eval-tokens',type=int,default=VAL_TOKENS)
    args=ap.parse_args()
    if args.eval_tokens != VAL_TOKENS: raise SystemExit('Use the required first 2,097,152 validation tokens.')
    if args.stride <= 0 or args.stride>=512: raise SystemExit('Set sliding stride between 1 and 511.')
    if args.source=='original':
        run=DIR/'outputs/sweeps/hw4_03_stack'/f'stack_s{args.seed}'
    else:
        run=EVIDENCE/'outputs/sweeps/hw4_corrective_1350_stack'/f'stack_s{args.seed}'
    if not (run/'model.pt').is_file():raise SystemExit(f'No model checkpoint in {run}; check --source')
    for p in (NANOLM/'nanolm/quant.py',NANOLM/'nanolm/models/gpt.py'):
        if not p.is_file(): raise SystemExit(f'Missing source {p}')
    sys.path.insert(0,str(NANOLM))
    import torch
    from nanolm.config import from_dict, RunConfig
    from nanolm.data import TokenData, byte_lut_tensors
    from nanolm.device import get_device
    from nanolm.models import build_model
    from nanolm.evaluate import evaluate
    from nanolm.quant import export_artifact, decompress, dequantize_state_dict

    os.chdir(NANOLM)  # data_meta holds paths relative to the professor's llm folder
    ckpt=torch.load(run/'model.pt',map_location='cpu',weights_only=False)
    cfg=from_dict(RunConfig,ckpt['config'])
    dinfo=get_device('mps','fp32')
    model=build_model(cfg.model).to(dinfo.device)
    model.recur_active=bool(cfg.model.recur_layers)
    model.load_state_dict(ckpt['model'])
    data=TokenData(ckpt['data_meta'])
    luts=byte_lut_tensors(ckpt['data_meta'],dinfo.device)
    T=cfg.eval.eval_seq_len or cfg.train.seq_len
    val=data.val_windows(T,args.eval_tokens)
    bs=cfg.eval.batch_size
    from nanolm.train import code_bytes
    code=int(code_bytes())

    dest=EVIDENCE/'artifacts'
    dest.mkdir(parents=True,exist_ok=True)
    stem=f'{args.source}_stack_s{args.seed}_int{args.bits}_{args.compressor}'
    artifact=dest/f'{stem}.bin'
    print('Exporting model from',run,flush=True)
    t0=time.monotonic()
    blob,reference_deq=export_artifact(model,args.bits,args.compressor)
    artifact.write_bytes(blob)
    reread=artifact.read_bytes()
    assert reread==blob,'Saved blob differs from in-memory compressed bytes'
    reloaded=dequantize_state_dict(decompress(reread,args.compressor))
    # Exact tensor equality verifies that inference uses actual decompressed on-disk bytes.
    assert reloaded.keys()==reference_deq.keys(),'Stored state dict keys differ'
    for k in reloaded:
        if not torch.equal(reloaded[k],reference_deq[k]):
            raise AssertionError(f'Round-trip tensor mismatch: {k}')
    model.load_state_dict({k:t.to(dinfo.device) for k,t in reloaded.items()})
    print('Verified on-disk compressed artifact byte-for-byte and tensor-for-tensor.',flush=True)
    print('Scoring quantized model without sliding: this may take several minutes.',flush=True)
    zero=evaluate(model,val,T,bs,luts,dinfo,stride=0)
    print('Scoring quantized model with sliding stride:',args.stride,flush=True)
    slide=evaluate(model,val,T,bs,luts,dinfo,stride=args.stride)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    codefiles=[NANOLM/'nanolm/models/gpt.py',NANOLM/'nanolm/quant.py']
    result={'source':args.source,'seed':args.seed,'saved_run':str(run),
            'artifact_path':str(artifact),'model_bytes':len(reread),
            'code_bytes':code,'total_artifact_bytes':len(reread)+code,
            'limit_bytes':6500000,'fits_limit':len(reread)+code<=6500000,
            'sha256':sha(artifact),'code_sources':[{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for p in codefiles],
            'checkpoint_sha256':sha(run/'model.pt'),'bits':args.bits,'compressor':args.compressor,
            'eval_tokens_requested':args.eval_tokens,'context_len':T,'batch_size':bs,
            'no_sliding_bpb':zero['bpb'],'no_sliding_scored_tokens':zero['tokens'],
            'sliding_stride':args.stride,'sliding_bpb':slide['bpb'],
            'sliding_scored_tokens':slide['tokens'],
            'roundtrip_decode_verified':True,'run_seconds':round(time.monotonic()-t0,1),
            'caveat':'This computes bpb after decoding on-disk quantized bytes; it does not score the compressed bitstream directly.'}
    out=dest/f'{stem}_verified.json'
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)
    if not result['fits_limit']:raise SystemExit('STOP: Artifact size exceeds 6.5 million bytes.')
    print('SUCCESS. Verified artifact and metrics:',out)


if __name__=='__main__':main()
