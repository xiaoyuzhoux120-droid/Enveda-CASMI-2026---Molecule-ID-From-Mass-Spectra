"""FRP5 variant notebooks: only the intended cells change; the resilient checks cell never fails the run for a
layer-status problem but still fails it for an invalid file. Runs cell 38 against a tiny stub environment."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from kaggle_frp5 import build_variants as bv

BASE = json.loads(bv.BASELINE.read_text(encoding='utf-8'))
ORIGINAL38 = ''.join(BASE['cells'][bv.CHECKS_CELL]['source'])


def stub_env(root, smiles, nnet_status='applied'):
    comp, work = root / 'comp', root / 'work'
    comp.mkdir(); work.mkdir()
    ids = [f'm{i}' for i in range(len(smiles))]
    pd.DataFrame({'molecule_id': ids, 'smiles': ['C'] * len(ids)}).to_csv(comp / 'sample_submission.csv', index=False)
    pd.DataFrame({'molecule_id': ids, 'smiles': smiles}).to_csv(work / 'submission.csv', index=False)
    (root / 'fr').mkdir(); (root / 'bundle').mkdir()
    for n in ['fragfeat.py', 'model.py', 'fr_model.pt']:
        (root / 'fr' / n).write_text('x')
    (root / 'bundle' / 'final_model.pt').write_text('x')
    applied = {'status': 'applied', 'selftest': {'lock_checks': 'passed', 'blend_checks': 'passed'}}
    return {'pd': pd, 'ROOT': str(work), 'COMP': comp, 'INPUT': root, 'OURS_BUNDLE': str(root / 'bundle'),
            '_f3_dir': root / 'fr', '_nnet_audit': {'status': nnet_status}, '_f3_audit': applied,
            '_p5_audit': {'status': 'applied', 'selftest': True, 'rerun': {'n_err': 0, 'molecules': len(ids),
                                                                         'is_rerun': True}},
            '_NNET_ARM': 'D', '_NNET_LOCK1': True, '_NNET_LAM': .35, '_F3_KEEP': 2, '_F3_W': 3.0,
            'PIPELINE_DONE': True, 'NEURAL_OK': True, 'OUTSIDERS_OK': True, 'CONSENSUS_OK': True,
            'OURS_NEURAL_OK': True, 'COMMIT_MODE': 'fast', 'IS_RERUN': True}, work


class VariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = bv.build()

    def test_only_intended_cells_change(self):
        expect = {'guarded': [27], 'entropy070': [27], 'resilient': [38], 'guarded_resilient': [27, 38], 'entropy070_resilient': [27, 38], 'cell22fix_resilient': [22, 38]}
        for name, info in self.manifest['variants'].items():
            self.assertEqual(info['changed_baseline_code_cells'], expect[name], name)
            nb = json.loads((bv.HERE.parent / info['notebook']).read_text(encoding='utf-8'))
            self.assertEqual(len(nb['cells']), len(BASE['cells']) + 1)
            code = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
            for bad in ['competitions submit', 'kaggle.json', 'KAGGLE_KEY', 'KAGGLE_API_TOKEN']:
                self.assertNotIn(bad, code)

    def test_cell22fix_is_switches_plus_patch(self):
        from kaggle_frp5 import cell_patches as cp
        info = self.manifest['variants']['cell22fix_resilient']
        nb = json.loads((bv.HERE.parent / info['notebook']).read_text(encoding='utf-8'))
        cell = ''.join(nb['cells'][1 + bv.MERGE_CELL]['source'])
        original = ''.join(BASE['cells'][bv.MERGE_CELL]['source'])
        self.assertTrue(cell.endswith(cp.patch_cell22(original)))
        self.assertIn('PXM_F2_FILTER = True', cell)
        self.assertIn('PXM_F4_FIRST_FINITE_NM = True', cell)
        self.assertNotIn('MASS_WATER_ADDUCTS', ''.join(nb['cells'][1 + 21]['source']))
        compile(cell, 'cell22', 'exec')

    def test_overlay_cell_compiles_and_pins_source(self):
        cell = bv.overlay_cell('guarded')
        compile(cell, 'cell27', 'exec')
        self.assertIn(bv.sha(bv.module_source()), cell)

    def run_cell(self, src, smiles, rerun=True, **kw):
        # the notebook pins the scorer's RDKit (2026.03.3); the local venv may differ, so only that pin is relaxed here
        assert src.count("rdkitVersion=='2026.03.3'") == 1
        src = src.replace("rdkitVersion=='2026.03.3'", "rdkitVersion==_rel_rdBase.rdkitVersion")
        with tempfile.TemporaryDirectory() as tmp:
            env, work = stub_env(Path(tmp), smiles, **kw)
            before = (work / 'submission.csv').read_bytes()
            old = os.environ.get('KAGGLE_IS_COMPETITION_RERUN')
            os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1' if rerun else ''
            try:
                exec(compile(src, 'cell38', 'exec'), env)
            finally:
                if old is None:
                    os.environ.pop('KAGGLE_IS_COMPETITION_RERUN')
                else:
                    os.environ['KAGGLE_IS_COMPETITION_RERUN'] = old
            self.assertEqual((work / 'submission.csv').read_bytes(), before)
            report = json.loads((work / 'release_validation.json').read_text())
            return env, report

    def test_original_fails_run_on_layer_status_resilient_records_it(self):
        good = ['CCO;c1ccccc1', 'CC(=O)O']
        resilient = bv.resilient_checks(ORIGINAL38)
        with self.assertRaises(AssertionError):            # the input-hash pins cannot match this stub
            self.run_cell(ORIGINAL38, good)
        env, report = self.run_cell(resilient, good, nnet_status='timeout')
        failures = report['soft_check_failures']
        self.assertTrue(any("_nnet_audit['status']=='applied'" in f for f in failures))
        self.assertTrue(any('_rel_gnps is not None' in f for f in failures))
        self.assertEqual(report['metric_identity_duplicates'], 0)

    def test_resilient_still_rejects_invalid_files(self):
        resilient = bv.resilient_checks(ORIGINAL38)
        for bad, why in ((['CCO;OCC', 'C'], 'duplicate metric identity'), (['CCO;not_a_smiles', 'C'], 'Invalid submission SMILES')):
            with self.assertRaisesRegex(AssertionError, why):
                self.run_cell(resilient, bad)


if __name__ == '__main__':
    unittest.main()


class CalibrationNotebookTests(unittest.TestCase):
    def test_calibration_notebook_in_sync_and_read_only(self):
        path = bv.calibration_notebook()
        nb = json.loads(path.read_text(encoding='utf-8'))
        for c in nb['cells'][1:]:
            compile(''.join(c['source']), 'cell', 'exec')
        code = ''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
        for name in ['overlay_v2.py', 'overlay_calibration.py', 'adduct_mass_calibration.py']:
            self.assertIn(bv.sha((bv.HERE / name).read_text(encoding='utf-8')), code)
        run_cell = ''.join(nb['cells'][2]['source'])
        self.assertIn('cal.run(', run_cell)
        self.assertNotIn('submission', run_cell)
        self.assertIn('amc.run(', ''.join(nb['cells'][3]['source']))
        self.assertNotIn('submission', ''.join(nb['cells'][3]['source']))
        for bad in ['competitions submit', 'kaggle.json', 'KAGGLE_KEY', 'KAGGLE_API_TOKEN', 'http://', 'https://']:
            self.assertNotIn(bad, code)
        meta = json.loads((path.parent / 'kernel-metadata.json').read_text())
        self.assertFalse(meta['enable_internet'] or meta['enable_gpu'])
