"""Hand-checkable edge cases for mass windows, adducts, ties, empty candidates and
missing fields. Expected values are computed by hand in the comments; tests that
document *legacy* behaviour assert what the historical code actually does today.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

import baseline
from casmi_exp import config as cfg
from casmi_exp import methods, metrics
from casmi_exp.runner import execute

PROTON = 1.007276466621
GLUCOSE = 180.0633881  # C6H12O6: 6*12 + 12*1.00782503223 + 6*15.99491461957
ETHANOL = 46.0418648   # C2H6O
QUERCETIN = 302.0426526  # C15H10O7

SMILES = {'ethanol': 'CCO', 'ether': 'COC',
          'quercetin': 'O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12'}
FORMULA = {'ethanol': 'C2H6O', 'ether': 'C2H6O', 'quercetin': 'C15H10O7'}
PEAKS = {'ethanol': [41.0, 43.0, 45.0335], 'ether': [41.0, 43.0, 45.0335],
         'quercetin': [153.018, 229.05, 303.05]}


def key(name):
    return Chem.MolToInchiKey(Chem.MolFromSmiles(SMILES[name]))[:14]


def library_row(name):
    return {'inchikey14': key(name), 'normalized_smiles': SMILES[name], 'ingest_lib': 'hand',
            'molecular_formula': FORMULA[name], 'ms2_mzs': PEAKS[name],
            'ms2_normalized_intensities': [1.0, .5, .8], 'precursor_mz': 0.0, 'adduct': '[M+H]+',
            'ionization_mode': 'positive', 'instrument_type': 'hand', 'collision_energy_ev': [20.0],
            'precursor_error_ppm': 0.0}


def query(molecule_id, precursor, adduct, peaks, intensities=(1.0, .5, .8)):
    return {'molecule_id': molecule_id, 'ms2_mzs': list(peaks) if peaks is not None else None,
            'ms2_normalized_intensities': list(intensities) if intensities is not None else None,
            'precursor_mz': precursor, 'adduct': adduct, 'ionization_mode': 'positive',
            'instrument_type': 'hand', 'collision_energy_ev': [20.0], 'precursor_error_ppm': 0.0}


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def library(self, names, filename='library.parquet'):
        path = self.root / filename
        pd.DataFrame([library_row(n) for n in names]).to_parquet(path, index=False)
        return path


class AdductMassTests(unittest.TestCase):
    def test_hand_computed_neutral_masses(self):
        cases = [  # (adduct, precursor m/z computed by hand from glucose)
            ('[M+H]+', GLUCOSE + PROTON),                    # 181.0706646
            ('[M-H]-', GLUCOSE - PROTON),                    # 179.0561116
            ('[M+Na]+', GLUCOSE + 22.989218),                # Na+ = Na - e
            ('[M+Cl]-', GLUCOSE + 34.969402),                # Cl- = Cl + e
            ('[M+2H]2+', (GLUCOSE + 2 * PROTON) / 2),        # 91.0389706
            ('[M-2H]2-', (GLUCOSE - 2 * PROTON) / 2),        # 89.0244175
            ('[2M+H]+', 2 * GLUCOSE + PROTON),               # 361.1340527
            ('[M+H-H2O]+', GLUCOSE + PROTON - 18.0105646840),
        ]
        for adduct, mz in cases:
            with self.subTest(adduct=adduct):
                self.assertAlmostEqual(methods.neutral_mass(mz, adduct, 'extended'), GLUCOSE, places=5)

    def test_legacy_table_does_not_know_multicharge(self):
        self.assertTrue(np.isnan(methods.neutral_mass((GLUCOSE + 2 * PROTON) / 2, '[M+2H]2+')))
        self.assertAlmostEqual(methods.neutral_mass(GLUCOSE - PROTON, '[M-H]-'), GLUCOSE, places=5)

    def test_unparseable_adducts_are_none_not_zero(self):
        for text in ['M+H', '[M+H]', '[M+Xx]+', '', None, '[M+H]+ junk', '[0M+H]+', '[M+H]0+', 'nan']:
            with self.subTest(text=text):
                self.assertIsNone(methods.parse_adduct(text))
                self.assertTrue(np.isnan(methods.neutral_mass(200.0, text, 'extended')))

    def test_center_status(self):
        good = pd.DataFrame([query('a', GLUCOSE + PROTON, '[M+H]+', [50]),
                             query('a', GLUCOSE - PROTON, '[M-H]-', [50])])
        self.assertEqual(methods.center_info(good)['status'], 'ok')
        partial = pd.DataFrame([query('a', GLUCOSE + PROTON, '[M+H]+', [50]),
                                query('a', None, '[M+H]+', [50]), query('a', 300.0, 'weird', [50])])
        info = methods.center_info(partial)
        self.assertEqual((info['status'], info['used'], info['total']), ('partial', 1, 3))
        self.assertEqual(info['unparsed_adducts'], ['[M+H]+', 'weird'])
        none = pd.DataFrame([query('a', 200.0, 'weird', [50]), query('a', np.nan, '[M+H]+', [50])])
        self.assertEqual(methods.center_info(none), {'center': None, 'status': 'unparseable', 'used': 0,
                                                     'total': 2, 'unparsed_adducts': ['[M+H]+', 'weird']})
        # 180 vs 200 Da: spread 20 Da >> 2 x 0.0063 Da window
        mixed = pd.DataFrame([query('a', GLUCOSE + PROTON, '[M+H]+', [50]),
                              query('a', 200 + PROTON, '[M+H]+', [50])])
        self.assertEqual(methods.center_info(mixed)['status'], 'inconsistent')


class WindowBoundaryTests(Fixture):
    def test_35ppm_boundary_positive_negative_and_doubly_charged(self):
        lib = self.library(['quercetin'])
        target = key('quercetin')
        for ppm, expected in [(34.5, True), (35.5, False), (-34.5, True), (-35.5, False)]:
            neutral = QUERCETIN * (1 + ppm * 1e-6)
            rows = [query('pos', neutral + PROTON, '[M+H]+', PEAKS['quercetin']),
                    query('neg', neutral - PROTON, '[M-H]-', PEAKS['quercetin']),
                    query('z2', (neutral + 2 * PROTON) / 2, '[M+2H]2+', PEAKS['quercetin'])]
            ranked = methods.run('retrieval', pd.DataFrame(rows), lib, params={'adducts': 'extended'})
            for mid in ['pos', 'neg', 'z2']:
                with self.subTest(ppm=ppm, ion=mid):
                    self.assertEqual(target in [r[0] for r in ranked[mid]], expected)

    def test_legacy_prefilter_has_no_floor(self):
        # Ethanol at +0.004 Da = 86.9 ppm: outside 35 ppm (0.0016 Da), inside the 0.006 Da floor.
        lib = self.library(['ethanol', 'quercetin'])
        kept_low, _ = baseline.load_candidates(lib, [ETHANOL + 0.004, QUERCETIN])
        self.assertEqual([r[1] for r in kept_low], [key('quercetin')])  # ethanol pruned
        q = pd.DataFrame([query('eth', ETHANOL + 0.004 + PROTON, '[M+H]+', PEAKS['ethanol']),
                          query('que', QUERCETIN + PROTON, '[M+H]+', PEAKS['quercetin'])])
        legacy = methods.run('legacy_consensus', q, lib)
        # Window around 46.0459 is empty, so legacy falls back to the nearest records: quercetin.
        self.assertEqual([r[0] for r in legacy['eth']], [key('quercetin')])
        with_floor = methods.run('retrieval', q, lib)
        self.assertEqual(with_floor['eth'][0][0], key('ethanol'))
        without = methods.run('retrieval', q, lib, params={'prefilter_floor': False})
        self.assertEqual(without['eth'], [])

    def test_legacy_load_with_no_targets_raises(self):
        lib = self.library(['quercetin'])
        with self.assertRaises(IndexError):  # all adducts unknown -> no targets at all
            baseline.load_candidates(lib, [])


class UnparseableAdductTests(Fixture):
    def test_legacy_uses_mass_zero_but_new_code_flags_it(self):
        lib = self.library(['ethanol', 'quercetin'])
        q = pd.DataFrame([query('bad', QUERCETIN + PROTON, '[M+Unknown]+', PEAKS['quercetin']),
                          query('que', QUERCETIN + PROTON, '[M+H]+', PEAKS['quercetin'])])
        legacy, info = methods.run_with_info('legacy_baseline', q, lib)
        # center 0 -> nearest-150 fallback over the pre-filtered records (only quercetin kept)
        self.assertEqual([r[0] for r in legacy['bad']], [key('quercetin')])
        self.assertEqual(info['legacy_zero_center_molecules'], ['bad'])
        self.assertEqual(methods.run('retrieval', q, lib)['bad'], [])


class TieTests(Fixture):
    def test_tie_order(self):
        ether, ethanol = key('ether'), key('ethanol')
        self.assertLess(ether, ethanol)  # 'LCGLN...' < 'LFQSC...'
        q = pd.DataFrame([query('a', ETHANOL + PROTON, '[M+H]+', PEAKS['ethanol'])])
        for order in (['ethanol', 'ether'], ['ether', 'ethanol']):
            lib = self.library(order, f'lib_{order[0]}.parquet')
            expected_input = [key(n) for n in order]
            with self.subTest(order=order):
                # legacy baseline (default): equal scores keep library input order
                self.assertEqual([r[0] for r in methods.run('legacy_baseline', q, lib)['a']], expected_input)
                det = methods.run('legacy_baseline', q, lib, params={'deterministic': True})
                self.assertEqual([r[0] for r in det['a']], [ether, ethanol])
                self.assertEqual([r[0] for r in methods.run('legacy_consensus', q, lib)['a']], [ether, ethanol])
                ours = methods.run('retrieval', q, lib)['a']
                self.assertEqual([r[0] for r in ours], [ether, ethanol])
                self.assertEqual(ours[0][2], ours[1][2])
                none = methods.run('retrieval', q, lib, params={'tie_break': 'none'})['a']
                self.assertEqual([r[0] for r in none], expected_input)


class EmptyAndMissingTests(Fixture):
    def test_empty_candidates(self):
        lib = self.library(['quercetin'])
        q = pd.DataFrame([query('far', 500 + PROTON, '[M+H]+', [100, 200], [1.0, .5]),
                          query('que', QUERCETIN + PROTON, '[M+H]+', PEAKS['quercetin'])])
        self.assertEqual(methods.run('retrieval', q, lib)['far'], [])
        # legacy: empty window -> nearest records fallback, never an empty list here
        self.assertEqual([r[0] for r in methods.run('legacy_baseline', q, lib)['far']], [key('quercetin')])
        truth = pd.DataFrame({'molecule_id': ['far'], 'inchikey14': ['XXXXXXXXXXXXXX']})
        frame = metrics.per_molecule({'far': []}, truth)
        self.assertEqual((frame['rank'].iat[0], frame.n_predicted.iat[0]), (0, 0))

    def test_missing_fields(self):
        self.assertEqual(methods.vectorize(None, None, methods.RETRIEVAL_DEFAULTS), {})
        self.assertEqual(methods.vectorize([100., 200.], [1.], methods.RETRIEVAL_DEFAULTS), {})
        with self.assertRaises(IndexError):  # documents legacy behaviour on length mismatch
            baseline.vectorize([100., 200.], [1.])
        q = pd.DataFrame([query('a', 200., '[M+H]+', None, None),
                          query('b', 200., '[M+H]+', [100., 200.], [1.]),
                          query('c', None, '[M+H]+', [100.]  , [1.]),
                          query('d', 200., '[M+H]+', [100.], [1.])])
        issues = {(p['molecule_id'], p['issue']) for p in methods.query_problems(q)}
        self.assertEqual(issues, {('a', 'missing_peaks'), ('b', 'peak_length_mismatch'), ('c', 'missing_precursor')})


class BadRowRunnerTests(unittest.TestCase):
    def test_runner_errors_or_drops_bad_rows(self):
        from casmi_exp.synthetic import generate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            generate(root / 'synthetic', seed=5, molecules=120, test_molecules=10, decoys=10)
            test = pd.read_parquet(root / 'synthetic' / 'test.parquet')
            test.at[0, 'ms2_normalized_intensities'] = [1.0]  # length mismatch
            test.to_parquet(root / 'synthetic' / 'test.parquet', index=False)
            overrides = [f'data.train={json.dumps(str(root / "synthetic/train.parquet"))}',
                         f'data.test={json.dumps(str(root / "synthetic/test.parquet"))}',
                         f'data.test_labels={json.dumps(str(root / "synthetic/test_labels.parquet"))}',
                         f'output_root={json.dumps(str(root / "runs" / "synthetic"))}',
                         'protocol.kind="labelled_test"', 'metrics.bootstrap=10', 'analysis.plots=false',
                         'method.name="legacy_baseline"']
            with self.assertRaisesRegex(ValueError, 'malformed query rows'):
                execute(cfg.load(None, overrides), 'bad')
            run_dir, result, _ = execute(cfg.load(None, overrides + ['protocol.bad_rows="drop"']), 'drop')
            self.assertEqual(result['data_stats']['dropped_query_rows'], 1)
            self.assertTrue((run_dir / 'dropped_query_rows.csv').exists())


if __name__ == '__main__':
    unittest.main()
