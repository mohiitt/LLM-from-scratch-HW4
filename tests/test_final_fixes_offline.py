"""Offline tests of Task4 evidence assembly only (no Mac, torch, or GPU)."""
import hashlib, importlib.util, json, tempfile, unittest
from pathlib import Path

MODFILE=Path(__file__).resolve().parents[1]/'scripts/hw4_final_fixes.py'
spec=importlib.util.spec_from_file_location('hw4_final_fixes',MODFILE)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class ReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.old=(m.ROOT,m.COR,m.DEST,m.ART,m.LOG)
        m.ROOT=Path(self.tmp.name)
        m.COR=m.ROOT/'HW4_Iteration_02_Results'
        m.DEST=m.COR/'corrected_compression_review'
        m.ART=m.COR/'artifacts'
        m.LOG=m.DEST/'logs'
        source=m.COR/'provenance/source_snapshot.json'
        source.parent.mkdir(parents=True,exist_ok=True)
        source.write_text(json.dumps({'files':{'nanolm/models/gpt.py':{'bytes':17490},'nanolm/quant.py':{'bytes':4248}}}))
        for seed in m.SEEDS:
            r=m.run_dir(seed);r.mkdir(parents=True)
            (r/'model.pt').write_bytes(f'fake checkpoint {seed}'.encode())
            (r/'metrics.json').write_text(json.dumps({'steps':1350,'tokens_seen':22118400,'val_tokens':2097152}))
            v=(1.714,1.715,1.716)[m.SEEDS.index(seed)]
            grids={'eval_tokens':m.TKN,'eval_seq_len':512,'stride':[{'stride':0,'bpb':v},{'stride':128,'bpb':v-0.043}], 'quant':[]}
            for b in (8,6,4):
                for c in ('zlib','lzma'):
                    grids['quant'].append({'bits':b,'compressor':c,'bytes':6000000-(8-b)*100000,
                                           'bpb':v+(8-b)*0.0006+0.00006})
            (r/'compress.json').write_text(json.dumps(grids))
            m.ART.mkdir(parents=True,exist_ok=True)
            blob=m.verified_bin(seed);blob.write_bytes(b'x'*1024)
            data={'source':'corrective','seed':seed,'bits':8,'compressor':'zlib','total_artifact_bytes':1024+21738,
                  'sliding_scored_tokens':m.TKN,'no_sliding_scored_tokens':m.TKN,
                  'roundtrip_decode_verified':True,'sha256':hashlib.sha256(blob.read_bytes()).hexdigest(),
                  'checkpoint_sha256':m.sha(r/'model.pt'),'model_bytes':1024,'code_bytes':21738,
                  'no_sliding_bpb':v+0.00006,'sliding_bpb':v-0.043+0.00006}
            m.verified_json(seed).write_text(json.dumps(data))
    def tearDown(self):
        m.ROOT,m.COR,m.DEST,m.ART,m.LOG=self.old
        self.tmp.cleanup()
    def test_grid_complete(self):
        self.assertTrue(all(m.valid_grid(i) for i in m.SEEDS))
        self.assertTrue(all(m.valid_verified(i) for i in m.SEEDS))
    def test_report_tables(self):
        # The evidence assembly should reject mismatched blob bytes; then allow matching input.
        with self.assertRaisesRegex(RuntimeError,'Artifact bytes differ'):
            m.analysis()
        for seed in m.SEEDS:
            grid=m.run_dir(seed)/'compress.json'
            data=json.loads(grid.read_text())
            for rec in data['quant']:
                if rec['bits']==8 and rec['compressor']=='zlib':rec['bytes']=1024
            grid.write_text(json.dumps(data))
        rows,fr=m.analysis()
        self.assertEqual(len(rows),18)
        self.assertEqual(len(fr),3)
        self.assertTrue((m.DEST/'corrected_leaderboard.json').exists())
        t=(m.DEST/'HW4_Task4_Corrected_Results.md').read_text()
        self.assertIn('corrected 1,350-step',t)
        self.assertIn('Depth recurrence',t)
        self.assertIn('1,350-step baseline',t)

if __name__=='__main__':unittest.main()
