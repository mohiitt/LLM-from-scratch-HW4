import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SRC=Path(__file__).resolve().parents[1]/'scripts/hw4_corrective.py'
spec=importlib.util.spec_from_file_location('hw4_corrective_test_module',SRC)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class KitTests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory()
        self.root=Path(self.t.name)
        self.restore=(m.PROJECT,m.RESULTS,m.OUTPUTS,m.ANALYSIS,m.PROV,m.SWEEPS)
        m.PROJECT=self.root
        m.RESULTS=self.root/'HW4_Iteration_02_Results'
        m.OUTPUTS=m.RESULTS/'outputs'
        m.ANALYSIS=m.RESULTS/'analysis'
        m.PROV=m.RESULTS/'provenance'
        m.SWEEPS=m.RESULTS/'sweeps'
    def tearDown(self):
        m.PROJECT,m.RESULTS,m.OUTPUTS,m.ANALYSIS,m.PROV,m.SWEEPS=self.restore
        self.t.cleanup()
    def run_mock(self,arm,seed,steps=1350,wrong=False):
        d=m.run_path(arm,seed)
        d.mkdir(parents=True,exist_ok=True)
        (d/'model.pt').write_bytes(b'checkpoint')
        (d/'meta.json').write_text('{}')
        cfg={'name':arm,'seed':seed,'device':'mps','precision':'fp32',
             'train':{'max_steps':1350,'max_time_sec':5400},
             'eval':{'final_eval_tokens':2097152,'sliding_stride':0},
             'data':{'source':'shards','sampler':'sequential'},
             'model':{'mlp':'relu2','residual_center':False,'recur_layers':[]}}
        if arm=='leaky_relu2':cfg['model']['mlp']='leaky_relu2'
        if arm=='residual_center':cfg['model']['residual_center']=True
        if arm=='stack':cfg['model'].update({'mlp':'leaky_relu2','residual_center':True})
        if arm=='depth_recur':cfg['model'].update({'recur_layers':[2,3],'recur_start_frac':0.35})
        if wrong:cfg['train']['max_time_sec']=1800
        (d/'config.yaml').write_text(m.yaml.safe_dump(cfg))
        vals={'baseline':1.73,'leaky_relu2':1.72,'residual_center':1.729,'stack':1.719,'depth_recur':1.728}
        metrics={'steps':steps,'tokens_seen':steps*16384,'train_time_sec':1800,
                 'tok_per_sec':12000,'val_tokens':2097152,'val_bpb':vals[arm]+seed*0.000001}
        (d/'metrics.json').write_text(json.dumps(metrics))
    def test_strict_steps(self):
        self.run_mock('baseline',1337)
        self.assertEqual(m.evaluate_run('baseline',1337)['state'],'complete_1350')
        self.run_mock('baseline',42,steps=1250)
        self.assertEqual(m.evaluate_run('baseline',42)['state'],'time_capped_early')
        self.assertFalse(m.evaluate_run('baseline',42)['compatible'])
    def test_reject_original_protocol(self):
        self.run_mock('stack',7,wrong=True)
        self.assertEqual(m.evaluate_run('stack',7)['state'],'PROTOCOL_MISMATCH')
    def test_analysis_does_not_mix_missing_or_capped_seeds(self):
        for seed in m.SEEDS:
            for arm in ('baseline','leaky_relu2','residual_center','stack'):
                self.run_mock(arm,seed)
        self.run_mock('baseline',42,steps=1250)
        m.all_summaries()
        t=(m.ANALYSIS/'matched_comparison.md').read_text()
        self.assertIn('| baseline | 2/3 |',t)
        self.assertIn('| leaky_relu2 | 3/3 |',t)
        self.assertIn('do not pool old and new', (m.ANALYSIS/'baseline.md').read_text())
        self.assertIn('Leave-one-out effects',t)
    def test_pack_does_not_include_checkpoint(self):
        self.run_mock('baseline',7)
        m.all_summaries()
        m.pack_small()
        import zipfile
        with zipfile.ZipFile(m.RESULTS/'HW4_Reviewer_Corrective_Evidence.zip') as z:
            self.assertTrue(any(n.endswith('metrics.json') for n in z.namelist()))
            self.assertFalse(any(n.endswith('model.pt') for n in z.namelist()))

if __name__=='__main__':unittest.main()
