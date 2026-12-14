"""FRP5 cells 21/22 patches (layer review F2-F4), run on the REAL cell sources with a stub environment.

The stub provides only the files and globals cell 22 reads; lists and structures are hand-made, no competition data.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from kaggle_frp5 import build_variants as bv
from kaggle_frp5 import cell_patches as cp

BASE = json.loads(bv.BASELINE.read_text(encoding='utf-8'))
CELL21 = ''.join(BASE['cells'][21]['source'])
CELL22 = ''.join(BASE['cells'][22]['source'])
TAUT = rdMolStandardize.TautomerEnumerator()
GLUCOSE, FRUCTOSE = 'OCC1OC(O)C(O)C(O)C1O', 'OCC1(O)OCC(O)C(O)C1O'


def cell38_identity(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(TAUT.Canonicalize(m))[:14]


def cell38_accepts(text):
    keys = [cell38_identity(s) for s in text.split(';')]
    return None not in keys and len(set(keys)) == len(keys)


def run_cell22(src, lists, flags=None, spectra=None, lotus=None):
    """lists: {molecule_id: (physical, v2, custom)} as ';'-joined strings. Returns (submission frame, MERGE_REPORT)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / 'work'; inp = Path(tmp) / 'input'
        (root / 'variants').mkdir(parents=True); inp.mkdir()
        ids = list(lists)
        for k, path in enumerate([root / 'submission.csv', root / 'variants/submission_V2.csv',
                                  root / 'variants/submission_CUSTOM.csv']):
            pd.DataFrame({'molecule_id': ids, 'smiles': [lists[m][k] for m in ids]}).to_csv(path, index=False)
        if spectra is not None:
            spectra.to_parquet(root / 'effective_query_spectra.parquet', index=False)
        if lotus is not None:
            (inp / 'lotus').mkdir()
            lotus.to_parquet(inp / 'lotus' / 'candidates_lotus.parquet', index=False)
        env = dict(ROOT=root, INPUT=inp, SAMPLE_IDS=ids, FRAG_ON_V2=True, PROVENANCE=False, PARALLAX_DIAGNOSTICS={},
                   identity_map=lambda: {}, LIB_HIT_GATE=0.78, POP_W=.12, SPEC_W=.12, NP_W=.12, PIN_OLD_LEADER=True,
                   OUTSIDER_FILL=True, MASS_PEN={}, PIPELINE_DONE=True, IS_RERUN=True, COMMIT_MODE='fast',
                   **(flags or {}))
        exec(compile(src, 'cell22', 'exec'), env)
        return (root / 'submission.csv').read_bytes(), env['MERGE_REPORT']


def as_lists(raw):
    from io import BytesIO
    f = pd.read_csv(BytesIO(raw), dtype=str, keep_default_na=False)
    return dict(zip(f.molecule_id, f.smiles))


CLEAN = {'m1': ('CCO;CCN;CCC', 'CCO;CCN;CCC', 'CCO;CCC;CCN'), 'm2': ('c1ccccc1;CC(=O)O', 'c1ccccc1;CC(=O)O',
                                                                     'c1ccccc1;CC(=O)O')}
DUP = {'m1': ('CCO;CCN', 'CCO;CCN', 'CCO;CCN;OCC'), 'm2': ('CC;CCC', 'CC;CCC', 'CC;CCC')}
BAD = {'m1': ('CCO;C1CC;CCN', 'CCO;C1CC;CCN', 'CCO;C1CC;CCN'), 'm2': ('CC;CCC', 'CC;CCC', 'CC;CCC')}
ON = {'PXM_F2_FILTER': True, 'PXM_F4_FIRST_FINITE_NM': True}


class Cell22Tests(unittest.TestCase):
    patched = cp.patch_cell22(CELL22)

    def test_f2_reproduce_and_fix_duplicate(self):
        raw, rep = run_cell22(CELL22, DUP)
        self.assertEqual(rep['status'], 'applied')
        self.assertEqual(as_lists(raw)['m1'], 'CCO;CCN;OCC')          # step 3 re-adds OCC (same identity as CCO)
        self.assertFalse(cell38_accepts(as_lists(raw)['m1']))          # cell 38 would stop a competition rerun
        raw2, rep2 = run_cell22(self.patched, DUP, ON)
        self.assertEqual(as_lists(raw2)['m1'], 'CCO;CCN')
        self.assertEqual((rep2['f2_removed_duplicates'], rep2['f2_rows']), (1, 1))

    def test_f2_reproduce_and_fix_unparseable(self):
        raw, _ = run_cell22(CELL22, BAD)
        self.assertEqual(as_lists(raw)['m1'], 'CCO;C1CC;CCN')
        self.assertFalse(cell38_accepts(as_lists(raw)['m1']))
        raw2, rep2 = run_cell22(self.patched, BAD, ON)
        self.assertEqual(as_lists(raw2)['m1'], 'CCO;CCN')
        self.assertEqual(rep2['f2_removed_unparseable'], 1)

    def test_switches_off_or_clean_input_is_byte_identical(self):
        for lists in (CLEAN, DUP, BAD):
            self.assertEqual(run_cell22(CELL22, lists)[0], run_cell22(self.patched, lists)[0])
        raw, rep = run_cell22(self.patched, CLEAN, ON)
        self.assertEqual(raw, run_cell22(CELL22, CLEAN)[0])
        self.assertEqual(rep['f2_rows'], 0)

    def test_f4_first_finite_neutral_mass(self):
        lists = {'m1': ('CCO;CCN', 'CCO;CCN', 'CCO;CCN'), 'm2': ('CC;CCC', 'CC;CCC', 'CC;CCC')}
        spectra = pd.DataFrame({'molecule_id': ['m1', 'm1', 'm2'], 'nm': [np.nan, 180.06339, 40.0]})
        lotus = pd.DataFrame({'monoisotopic_mass': [180.06339, 180.06339], 'smiles': [GLUCOSE, FRUCTOSE]})
        raw, rep = run_cell22(CELL22, lists, spectra=spectra, lotus=lotus)
        self.assertEqual(as_lists(raw)['m1'], 'CCO;CCN')               # first spectrum has no mass -> no LOTUS fill
        raw2, rep2 = run_cell22(self.patched, lists, ON, spectra=spectra, lotus=lotus)
        self.assertEqual(as_lists(raw2)['m1'], f'CCO;CCN;{GLUCOSE};{FRUCTOSE}')   # appended after existing entries
        self.assertEqual(rep2['f4_molecules_recovered'], 1)
        self.assertTrue(cell38_accepts(as_lists(raw2)['m1']))
        # a molecule whose first spectrum already has a mass is unchanged
        spectra_ok = pd.DataFrame({'molecule_id': ['m1', 'm1', 'm2'], 'nm': [180.06339, np.nan, 40.0]})
        self.assertEqual(run_cell22(CELL22, lists, spectra=spectra_ok, lotus=lotus)[0],
                         run_cell22(self.patched, lists, ON, spectra=spectra_ok, lotus=lotus)[0])


class Cell21Tests(unittest.TestCase):
    def run_cell21(self, src, flags=None):
        with tempfile.TemporaryDirectory() as tmp:
            comp, root = Path(tmp) / 'comp', Path(tmp) / 'work'
            comp.mkdir(); root.mkdir()
            # m1: glucose seen only as [M-H2O+H]+ (163.06010); m2: glucose as [M+H]+
            pd.DataFrame({'molecule_id': ['m1', 'm2'], 'precursor_mz': [163.060097, 181.070664],
                          'adduct': ['[M-H2O+H]+', '[M+H]+']}).to_parquet(comp / 'test.parquet', index=False)
            pd.DataFrame({'molecule_id': ['m1', 'm1', 'm2'], 'smiles': [GLUCOSE, 'OCC(O)C(O)C(O)C(O)CO', GLUCOSE]}
                         ).to_parquet(root / 'neural_candidate_features.parquet', index=False)
            env = dict(pd=pd, np=np, COMP=comp, ROOT=root, MASS_ON=True, PIPELINE_DONE=True, MASS_CENTER=-1.5,
                       MASS_FREE=3.0, MASS_FULL=8.0, MASS_W=0.15, V8='MASS', **(flags or {}))
            exec(compile(src, 'cell21', 'exec'), env)
            return env['MASS_PPM'], env['MASS_PEN']

    def test_f3_reproduce_and_opt_in_patch(self):
        ppm, pen = self.run_cell21(CELL21)
        self.assertNotIn('m1', ppm)                                     # water-loss only molecule: no mass prior
        self.assertLess(abs(ppm['m2'][GLUCOSE]), 1.0)
        patched = cp.patch_cell21(CELL21)
        self.assertEqual(self.run_cell21(patched), (ppm, pen))          # switch off: identical
        ppm2, pen2 = self.run_cell21(patched, {'MASS_WATER_ADDUCTS': True})
        self.assertLess(abs(ppm2['m1'][GLUCOSE]), 1.0)                  # glucose within 1 ppm
        self.assertGreater(abs(ppm2['m1']['OCC(O)C(O)C(O)C(O)CO']), 1000)   # sorbitol (+2H) far off -> penalised
        self.assertIn('OCC(O)C(O)C(O)C(O)CO', pen2['m1'])


if __name__ == '__main__':
    unittest.main()


class AdductCalibrationTests(unittest.TestCase):
    def test_hand_made_train(self):
        from kaggle_frp5 import adduct_mass_calibration as amc
        glucose = 180.063388
        train = pd.DataFrame({
            'ingest_lib': ['enveda-180'] * 5 + ['gnps'],
            'inchikey14': ['WQZGKKKJIJFFOK'] * 5 + ['X'],
            # correct [M+H]+, correct [M-H2O+H]+, +2 ppm [M+H]+, a mislabeled [M+Na]+ (really [M+H]+), unknown adduct
            'adduct': ['[M+H]+', '[M-H2O+H]+', '[M+H]+', '[M+Na]+', '[M+Xx]+', '[M+H]+'],
            'precursor_mz': [181.070664, 163.060097, 181.070664 + glucose * 2e-6, 181.070664, 200.0, 181.07],
            'molecular_formula': ['C6H12O6'] * 6})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'train.parquet'
            train.to_parquet(path, index=False)
            summary, table = amc.run(path, Path(tmp) / 'out', log=lambda *x: None)
        t = table.set_index('adduct')
        self.assertEqual(summary['spectra'], 5)                       # gnps row excluded
        self.assertEqual(summary['unparsed_adduct_spectra'], 1)
        self.assertEqual(t.loc['[M+H]+', 'spectra'], 2)
        self.assertLess(abs(t.loc['[M+H]+', 'ppm_median'] - 1.0), 0.05)  # (0 + 2) / 2 ppm
        self.assertLess(abs(t.loc['[M-H2O+H]+', 'ppm_median']), 1.0)
        self.assertEqual(t.loc['[M+Na]+', 'outside_guard'], 1.0)      # the mislabeled spectrum
        self.assertFalse(t.loc['[M-H2O+H]+', 'in_cell21_table'])
        self.assertEqual(amc.formula_mass('C6H12O6'), amc.formula_mass('C6H12O6+'))
