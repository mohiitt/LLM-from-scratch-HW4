from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import sys

import pytest
import yaml

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/'scripts'))
import hw4
import install_original_feature


def fake_llm(tmp_path):
    d=tmp_path/'llm'
    (d/'nanolm/configs/laptop').mkdir(parents=True)
    (d/'nanolm/configs/laptop/L5_golf_mini.yaml').write_text('name: L5_golf_mini\n')
    (d/'nanolm/models').mkdir(parents=True)
    (d/'nanolm/tests').mkdir(parents=True)
    (d/'nanolm/config.py').write_text('class ModelConfig:\n    attn_gate: bool = False              # per-head sigmoid gate on the attention output\n')
    (d/'nanolm/models/gpt.py').write_text('class GPT:\n    def forward(self):\n        x = self.drop(x)\n        x0, v0 = x, None\n')
    (d/'nanolm/tests/test_nanolm.py').write_text('GOLF_FEATURES = {\n    "recurrence": dict(recur_layers=[1, 2], recur_times=2),\n}\n')
    golf=d/'data/golf'
    (golf/'tokenizers').mkdir(parents=True)
    (golf/'tokenizers/fineweb_1024_bpe.model').write_text('test fake tokenizer')
    (golf/'fineweb10B_sp1024').mkdir(parents=True)
    with (golf/'fineweb10B_sp1024/000_train_000.bin').open('wb') as f: f.truncate(100_000_000)
    with (golf/'fineweb10B_sp1024/000_val_000.bin').open('wb') as f: f.truncate(5_000_000)
    return d


def write_fake_run(hw4, stage, name, seed, bpb, max_sec=1800):
    run=hw4.stage_root(stage)/f'{name}_s{seed}'
    run.mkdir(parents=True,exist_ok=True)
    hw4.write_json(run/'metrics.json',{'name':name,'seed':seed,'val_bpb':bpb,'val_tokens':2097152,
        'tokens_seen':10000000,'train_time_sec':1000.,'params':6600000,'artifact_bytes':6200000,
        'code_bytes':30000,'fits_budget':True})
    (run/'config.yaml').write_text(yaml.safe_dump({
        'eval':{'final_eval_tokens':2097152},
        'data':{'source':'shards','sampler':'sequential'},
        'train':{'max_steps':2500,'batch_size':16,'seq_len':512,'grad_accum':2,'max_time_sec':max_sec}}
    ))
    (run/'model.pt').write_bytes(b'test-only fake; not a checkpoint')
    hw4.write_json(run/'meta.json',{'seed':seed,'git':{'dirty':True,'commit':'fake'}})
    return run


def test_feature_patch_is_idempotent_and_adds_explicit_causality(tmp_path):
    d=fake_llm(tmp_path)
    install_original_feature.install(d)
    config=(d/'nanolm/config.py').read_text()
    gpt=(d/'nanolm/models/gpt.py').read_text()
    test=(d/'nanolm/tests/test_nanolm.py').read_text()
    assert 'residual_center: bool = False' in config
    assert 'x = x - x.mean(dim=-1, keepdim=True)' in gpt
    assert 'def test_hw4_residual_center_changes_outputs_without_future_leakage' in test
    install_original_feature.install(d)
    assert (d/'nanolm/config.py').read_text() == config
    assert (d/'nanolm/models/gpt.py').read_text() == gpt
    assert (d/'nanolm/tests/test_nanolm.py').read_text() == test
    assert (d/'nanolm/models/gpt.py.hw4_original.bak').is_file()


def test_single_variable_sweeps_and_budget(tmp_path, monkeypatch):
    d=fake_llm(tmp_path)
    project=tmp_path/'project'
    project.mkdir()
    monkeypatch.setattr(hw4,'ROOT',project)
    monkeypatch.setattr(hw4,'llm_dir',lambda:d)
    hw4.init(1800)
    s0=yaml.safe_load(hw4.sweep_file('baseline').read_text())
    s1=yaml.safe_load(hw4.sweep_file('ablation').read_text())
    assert s0['seeds'] == [1337,42,7]
    assert s0['common']['train.max_steps']==2500
    assert s0['common']['eval.final_eval_tokens']==2097152
    assert s1['out_dir']==str(project/'outputs')
    assert len(s1['runs'])==3
    assert all(len(r['overrides']) <= 2 for r in s1['runs'])
    assert s0['common']['train.max_time_sec']==s1['common']['train.max_time_sec']==1800
    assert hw4.doctor() is True
    assert hw4.completion('baseline')['n_done']==0


def test_reuses_exact_loo_results_for_two_feature_stack(tmp_path,monkeypatch):
    d=fake_llm(tmp_path)
    project=tmp_path/'project';project.mkdir()
    monkeypatch.setattr(hw4,'ROOT',project)
    monkeypatch.setattr(hw4,'llm_dir',lambda:d)
    hw4.init(1800)
    for seed in hw4.SEEDS:
        write_fake_run(hw4,'baseline','baseline',seed,2.1000+seed/10000000)
        write_fake_run(hw4,'ablation','leaky_relu2',seed,2.0800+seed/10000000)
        write_fake_run(hw4,'ablation','depth_recur',seed,2.0900+seed/10000000)
        write_fake_run(hw4,'ablation','residual_center',seed,2.1050+seed/10000000)
    assert hw4.completion('baseline')['complete']
    assert hw4.completion('ablation')['complete']
    hw4.select_features(['leaky_relu2','depth_recur'])
    for seed in hw4.SEEDS:
        write_fake_run(hw4,'stack','stack',seed,2.0700+seed/10000000)
    assert hw4.completion('stack')['complete']
    assert hw4.completion('loo')['complete']
    assert hw4.completion('loo')['n_total']==6
    # No training is needed for exact two-feature LOO reuse.
    monkeypatch.setattr(hw4,'doctor',lambda strict=False:True)
    monkeypatch.setattr(hw4,'feature_verified',lambda:True)
    hw4.run_stage('loo')
    assert (project/'report/sections/loo.md').is_file()
    assert (project/'handoff/HW4_loo_Evidence.zip').is_file()
    assert 'loo_without_leaky_relu2' in (project/'report/sections/loo.md').read_text()


def test_compression_counts_code_bytes_not_just_blob(tmp_path,monkeypatch):
    d=fake_llm(tmp_path)
    project=tmp_path/'project';project.mkdir()
    monkeypatch.setattr(hw4,'ROOT',project)
    monkeypatch.setattr(hw4,'llm_dir',lambda:d)
    hw4.init(1800)
    for seed in hw4.SEEDS:
        run=write_fake_run(hw4,'stack','stack',seed,1.6+seed/1e8)
        hw4.write_json(run/'compress.json',{'eval_tokens':2097152,'quant':[
            {'bits':bits,'compressor':comp,'bytes':size,'bpb':bpb}
            for bits,size,bpb in ((8,6490000,1.61),(6,4900000,1.63),(4,3250000,1.69))
            for comp in ('zlib','lzma')
        ]})
    assert hw4.completion('compression')['complete']
    grid=hw4.analyze_compression()
    assert len(grid)==6
    # 6.49 MB blob + 0.03 MB code exceeds 6.5 MB; int8 is invalid.
    assert all(not r['fits_all'] for r in grid if r['bits']==8)
    assert all(r['fits_all'] for r in grid if r['bits']==6)
    best=hw4.read_json(project/'analysis/compression/leaderboard.json')
    assert best['bits']==6
    assert best['artifact_size_max_MB'] < 6.5
