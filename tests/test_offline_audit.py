import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import baseline
from casmi_exp import data, methods
from casmi_exp import offline_audit as oa
from casmi_exp.synthetic import generate


class ParityTests(unittest.TestCase):
    """offline_audit is self-contained for Kaggle; it must agree with the repository code."""

    def test_tables_and_parsers_match(self):
        self.assertEqual(oa.LEGACY_ADDUCT_MASS, baseline.ADDUCT_MASS)
        self.assertEqual(oa.ATOMIC_MASS, baseline.ATOMIC_MASS)
        self.assertEqual(oa.SPECIAL, methods.SPECIAL)
        for text in list(baseline.ADDUCT_MASS) + ['[M+2H]2+', '[M-2H]2-', '[2M+Na]+', '[M+H-H2O]+', 'M+H',
                                                  '[M+Xx]+', None, '[M+H]0+', '[M+H]+ junk']:
            ours, theirs = oa.parse_adduct(text), methods.parse_adduct(text)
            self.assertEqual(ours is None, theirs is None, text)
            if ours:
                self.assertAlmostEqual(ours(321.123), theirs(321.123), places=9)
        for formula in ['C6H12O6', 'C15H10O7', 'CHCl3', 'C2H5Br', 'bad', '', None]:
            a, b = oa.formula_mass(formula), baseline.formula_mass(formula)
            self.assertTrue((np.isnan(a) and np.isnan(b)) or a == b, formula)
        self.assertEqual(oa.signature([1., 2.], [3., 4.]), data.signature([1., 2.], [3., 4.]))


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        generate(cls.root / 'synthetic', seed=9, molecules=200, test_molecules=20, decoys=20)
        cls.dir = cls.root / 'synthetic'

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_legacy_record_masses_match_load_candidates(self):
        _, train = oa.scan(self.dir / 'train.parquet', 'train', list(oa.SCHEMA['train']))
        test = pd.read_parquet(self.dir / 'test.parquet')
        neutral = np.asarray([oa.neutral(p, a, 'legacy') for p, a in zip(test.precursor_mz, test.adduct)])
        records, _ = baseline.load_candidates(self.dir / 'train.parquet', neutral[np.isfinite(neutral)])
        np.testing.assert_array_equal(oa.legacy_record_masses(train, neutral[np.isfinite(neutral)]),
                                      np.asarray([r[0] for r in records]))

    def test_missing_inputs_message(self):
        with self.assertRaises(oa.MissingInputs) as ctx:
            oa.locate_inputs(self.root / 'nowhere', self.root / 'none.parquet', search_kaggle=False)
        text = str(ctx.exception)
        for role in ['train:', 'test:', 'external:', 'kaggle competitions download', 'kaggle datasets download']:
            self.assertIn(role, text)

    def test_schema_and_row_problems(self):
        frame = pd.read_parquet(self.dir / 'test.parquet').head(4).copy()
        frame['precursor_mz'] = frame.precursor_mz.astype(str)
        bad = self.root / 'bad_test.parquet'
        frame.drop(columns=['adduct']).to_parquet(bad, index=False)
        report = oa.schema_report(bad, 'test')
        self.assertFalse(report['ok'])
        self.assertEqual(report['missing_required'], ['adduct'])
        self.assertEqual(report['type_mismatches'], {'precursor_mz': {'expected': 'number', 'found': 'string'}})
        rows = pd.read_parquet(self.dir / 'test.parquet').head(4).copy()
        rows.at[0, 'ms2_mzs'] = []
        rows.at[1, 'ms2_normalized_intensities'] = [1.0]
        rows.at[2, 'precursor_mz'] = np.nan
        path = self.root / 'rows.parquet'
        rows.to_parquet(path, index=False)
        counters, _ = oa.scan(path, 'test', list(oa.SCHEMA['test']))
        self.assertEqual((counters['missing_peaks'], counters['peak_length_mismatch'], counters['missing_precursor']),
                         (1, 1, 1))

    def test_duplicate_report_by_hand(self):
        sig = oa.signature
        train = pd.DataFrame({'signature': [sig([50.], [1.]), sig([50.], [1.]), sig([60.], [1.]), sig([60.], [1.])],
                              'ingest_lib': ['enveda-np-examples', 'lib-a', 'lib-a', 'lib-b'],
                              'inchikey14': ['K1', 'K1', 'K2', 'K3']})
        test = pd.DataFrame({'signature': [sig([60.], [1.]), sig([70.], [1.])], 'molecule_id': ['t1', 't2']})
        report = oa.duplicate_report(train, test)
        self.assertEqual(report['train_duplicate_rows'], 2)
        self.assertEqual(report['signatures_with_conflicting_inchikey14'], 1)  # K2 vs K3
        self.assertEqual(report['enveda-np-examples_spectra_copied_in_other_sources'], 1)
        self.assertEqual(report['enveda-np-examples_molecules_with_a_copied_spectrum'], 1)
        self.assertEqual(report['test_molecules_with_an_identical_train_spectrum'], 1)

    def test_order_fingerprint(self):
        masses = np.array([3., 1., 2., 1., 3., 3.])
        fp = oa.order_fingerprint(masses, 'hand')
        self.assertEqual((fp['tied_values'], fp['rows_in_ties']), (2, 5))
        self.assertEqual(fp['stable_argsort_sha256'], oa._perm_digest(np.array([1, 3, 2, 0, 4, 5])))

    def test_full_audit_on_synthetic(self):
        report = oa.run(self.dir, self.dir / 'coconut_structures.parquet', self.root / 'audit_out',
                        search_kaggle=False)
        self.assertTrue(report['synthetic_marker']['synthetic'])
        self.assertTrue(all(s['ok'] for s in report['schema'].values()))
        self.assertEqual(report['structure_keys']['train_key_mismatch'], 0)
        for name in ['audit.json', 'SUMMARY.md', 'adducts_train.csv', 'test_molecule_groups.csv']:
            self.assertTrue((self.root / 'audit_out' / name).exists(), name)


class RealAuditTests(unittest.TestCase):
    def test_guards_and_synthetic_smoke(self):
        from casmi_exp.real_audit import run
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            generate(root / 'synthetic', seed=10, molecules=150, test_molecules=10, decoys=10)
            ext = root / 'synthetic' / 'coconut_structures.parquet'
            with self.assertRaisesRegex(ValueError, 'marked SYNTHETIC'):
                run(root / 'synthetic', ext, root / 'out')
            out_dir, summary = run(root / 'synthetic', ext, root / 'out', max_molecules=15, synthetic_smoke=True)
            self.assertEqual(out_dir.parent, root / 'out' / 'synthetic')
            self.assertTrue((out_dir / 'SYNTHETIC_SMOKE_AUDIT.md').exists())
            errors = {k: v for k, v in summary['validation_runs'].items() if 'error' in v}
            self.assertEqual(errors, {})
            self.assertIn('determinism_known', summary['comparisons'])
            hashes = {v['query_set_sha256'] for k, v in summary['validation_runs'].items() if k.startswith('known-')}
            self.assertEqual(len(hashes), 1)  # every known/dev method saw the same queries


class NotebookTests(unittest.TestCase):
    def test_notebook_in_sync_and_safe(self):
        from casmi_exp.kaggle_notebook import NOTEBOOK, embedded_source, notebook
        committed = json.loads(NOTEBOOK.read_text())
        self.assertEqual(committed, json.loads(json.dumps(notebook())),
                         'run: python -m casmi_exp build-kaggle-notebook')
        code = ''.join(''.join(c['source']) for c in committed['cells'] if c['cell_type'] == 'code')
        self.assertIn(embedded_source(), code)
        for forbidden in ['competitions submit', 'kaggle.json', 'KAGGLE_KEY', 'KAGGLE_USERNAME', 'submission.csv',
                          'import kaggle', 'requests.', 'urllib', 'http://', 'https://', 'argparse']:
            self.assertNotIn(forbidden, code, forbidden)
        self.assertIn("/kaggle/working/casmi_offline_audit", code)


if __name__ == '__main__':
    unittest.main()
