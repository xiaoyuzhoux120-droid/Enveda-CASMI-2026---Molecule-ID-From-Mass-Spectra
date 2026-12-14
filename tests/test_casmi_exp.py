import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from baseline import ADDUCT_MASS
from casmi_exp import config as cfg
from casmi_exp import data, methods, metrics
from casmi_exp.runner import execute
from casmi_exp.synthetic import generate


class SyntheticFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        generate(cls.root / 'synth', seed=3, molecules=250, test_molecules=30, decoys=60)
        cls.train = cls.root / 'synth' / 'train.parquet'
        cls.external = cls.root / 'synth' / 'coconut_structures.parquet'

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def config(self, **protocol):
        c = cfg.load(None, [f'data.train={json.dumps(str(self.train))}',
                            f'data.external_structures={json.dumps(str(self.external))}',
                            f'output_root={json.dumps(str(self.root / "runs"))}',
                            'protocol.split="all"', 'metrics.bootstrap=50', 'analysis.plots=false'])
        c['protocol'].update(protocol)
        return c


class DataProtocolTests(SyntheticFixture):
    def test_known_library_excludes_query_spectra_and_copies(self):
        p = self.config()['protocol']
        queries, truth, lib, stats = data.build(self.train, p, 42, self.root / 'w1')
        self.assertFalse(set(data.LABEL_COLUMNS) & set(queries.columns))
        library = pd.read_parquet(lib)
        q = {data.signature(m, i) for m, i in zip(queries.ms2_mzs, queries.ms2_normalized_intensities)}
        l = {data.signature(m, i) for m, i in zip(library.ms2_mzs, library.ms2_normalized_intensities)}
        self.assertFalse(q & l)
        # known protocol keeps at least one other spectrum of each query molecule
        self.assertGreater(library.inchikey14.isin(truth.inchikey14).sum(), 0)
        total = len(pd.read_parquet(self.train))
        self.assertEqual(total, stats['library_spectra'] + stats['removed_query_spectra']
                         + stats['removed_identical_copies'])

    def test_copy_exclusion_is_counted(self):
        p = self.config(exclude_identical_copies=False)['protocol']
        _, _, _, off = data.build(self.train, p, 42, self.root / 'w2')
        p = self.config(exclude_identical_copies=True)['protocol']
        _, _, _, on = data.build(self.train, p, 42, self.root / 'w3')
        self.assertEqual(off['removed_identical_copies'], 0)
        self.assertEqual(off['library_spectra'] - on['library_spectra'], on['removed_identical_copies'])

    def test_unknown_masks_every_query_structure(self):
        p = self.config(kind='unknown', max_query_molecules=40)['protocol']
        _, truth, lib, _ = data.build(self.train, p, 42, self.root / 'w4')
        self.assertFalse(pd.read_parquet(lib).inchikey14.isin(truth.inchikey14).any())

    def test_source_protocol_removes_source(self):
        p = self.config(query_source='enveda-np-examples',
                        exclude_source_from_library='enveda-np-examples', max_query_molecules=None)['protocol']
        _, truth, lib, _ = data.build(self.train, p, 42, self.root / 'w5')
        library = pd.read_parquet(lib)
        self.assertFalse((library.ingest_lib == 'enveda-np-examples').any())
        self.assertTrue((truth.query_source == 'enveda-np-examples').all())


class MethodTests(SyntheticFixture):
    def test_adduct_parser_matches_legacy_table(self):
        for adduct, shift in ADDUCT_MASS.items():
            self.assertAlmostEqual(methods.parse_adduct(adduct)(500.0), 500.0 - shift, places=5)
        self.assertAlmostEqual(methods.parse_adduct('[M+2H]2+')(251.0), 2 * 251.0 - 2 * methods.PROTON, places=5)
        self.assertIsNone(methods.parse_adduct('garbage'))

    def test_default_retrieval_reproduces_legacy_consensus(self):
        p = self.config(max_query_molecules=60)['protocol']
        queries, truth, lib, _ = data.build(self.train, p, 42, self.root / 'w6')
        ours = methods.run('retrieval', queries, lib, params={'prefilter_floor': False})
        legacy = methods.run('legacy_consensus', queries, lib)
        a = metrics.per_molecule(ours, truth).set_index('molecule_id')['rank']
        b = metrics.per_molecule(legacy, truth).set_index('molecule_id')['rank']
        pd.testing.assert_series_equal(a, b)


class DeterminismTests(SyntheticFixture):
    def test_deterministic_mode_is_invariant_to_input_order(self):
        p = self.config(max_query_molecules=60)['protocol']
        queries, _, lib, _ = data.build(self.train, p, 42, self.root / 'w7')
        library = pd.read_parquet(lib)
        shuffled = self.root / 'w7' / 'shuffled.parquet'
        library.sample(frac=1, random_state=1).to_parquet(shuffled, index=False)
        external = pd.read_parquet(self.external)
        ext_shuffled = self.root / 'w7' / 'external_shuffled.parquet'
        external.sample(frac=1, random_state=2).to_parquet(ext_shuffled, index=False)
        for name, params in [('legacy_baseline', {}), ('legacy_improved', {'mode': 'enhanced'}),
                             ('legacy_hybrid', {})]:
            with self.subTest(name=name):
                params = dict(params, deterministic=True)
                first = methods.run(name, queries, lib, self.external, params)
                second = methods.run(name, queries, shuffled, ext_shuffled, params)
                self.assertEqual({k: [r[0] for r in v] for k, v in first.items()},
                                 {k: [r[0] for r in v] for k, v in second.items()})


class MetricTests(unittest.TestCase):
    def test_rank_duplicates_and_missing(self):
        truth = pd.DataFrame({'molecule_id': ['a', 'b', 'c'], 'inchikey14': ['K1', 'K2', 'K3']})
        preds = {'a': [('X', 'x', .9), ('X', 'x', .8), ('K1', 'k', .7)],  # duplicate takes a slot
                 'b': [(None, 'bad', None), ('K2', 'k', None)]}         # invalid SMILES takes a slot
        frame = metrics.per_molecule(preds, truth)
        self.assertEqual(frame['rank'].tolist(), [3, 2, 0])
        self.assertEqual(frame.duplicate_keys.tolist(), [1, 0, 0])
        self.assertEqual(frame.invalid_smiles.tolist(), [0, 1, 0])
        summary = metrics.summarize(frame, repetitions=10)
        self.assertAlmostEqual(summary['mrr'], (1 / 3 + 1 / 2) / 3)

    def test_rank_beyond_k_is_zero(self):
        truth = pd.DataFrame({'molecule_id': ['a'], 'inchikey14': ['T']})
        preds = {'a': [(f'K{i}', '', None) for i in range(25)] + [('T', '', None)]}
        frame = metrics.per_molecule(preds, truth)
        self.assertEqual(frame['rank'].iat[0], 0)
        self.assertEqual(frame.over_k.iat[0], 1)

    def test_matches_casmi_ml_metric(self):
        from casmi_ml.ranking import metrics as legacy_metrics
        rng = np.random.default_rng(0)
        keys = [f'K{i}' for i in range(40)]
        rankings = {k: list(rng.permutation(keys)[:30]) for k in keys[:20]}
        report, _ = legacy_metrics(rankings, {k: keys for k in rankings})
        truth = pd.DataFrame({'molecule_id': list(rankings), 'inchikey14': list(rankings)})
        ours = metrics.per_molecule({k: [(x, x, None) for x in v] for k, v in rankings.items()}, truth)
        self.assertAlmostEqual(report['mrr25'], ours.reciprocal_rank.mean())


class RunnerTests(SyntheticFixture):
    def test_run_is_deterministic_and_logged(self):
        c = self.config(max_query_molecules=40)
        d1, r1, _ = execute(c, 'det1')
        d2, r2, _ = execute(c, 'det2')
        self.assertEqual(r1['config_hash'], r2['config_hash'])
        self.assertEqual(r1['summary'], r2['summary'])
        self.assertEqual((d1 / 'predictions_keys.csv').read_text(), (d2 / 'predictions_keys.csv').read_text())
        env = json.loads((d1 / 'environment.json').read_text())
        self.assertEqual(env['data_kind'], 'synthetic')
        self.assertEqual(d1.parent, self.root / 'runs' / 'synthetic')
        log = pd.read_csv(self.root / 'runs' / 'synthetic' / 'experiment_log.csv')
        self.assertGreaterEqual(len(log), 2)
        for name in ['error_groups.csv', 'failure_modes.csv', 'per_molecule.csv', 'metrics.json']:
            self.assertTrue((d1 / name).exists(), name)

    def test_real_and_synthetic_are_separated(self):
        from casmi_exp.runlog import data_kind, kind_directory
        self.assertEqual(data_kind(self.train), 'synthetic')
        self.assertEqual(kind_directory('out', 'real'), Path('out/real'))
        self.assertEqual(kind_directory('out/synthetic', 'synthetic'), Path('out/synthetic'))
        with self.assertRaises(ValueError):
            kind_directory('reports/exp_synthetic', 'real')
        with self.assertRaises(ValueError):
            kind_directory('reports/real', 'synthetic')
        unmarked = self.root / 'unmarked'
        unmarked.mkdir(exist_ok=True)
        pd.read_parquet(self.train).to_parquet(unmarked / 'train.parquet', index=False)
        with self.assertRaisesRegex(ValueError, 'looks synthetic'):
            data_kind(unmarked / 'train.parquet')

    def test_override_parsing_and_hash(self):
        c = cfg.load(None, ['method.params.ppm=10', 'protocol.query_source=enveda-np-examples'])
        self.assertEqual(c['method']['params']['ppm'], 10)
        self.assertEqual(c['protocol']['query_source'], 'enveda-np-examples')
        self.assertNotEqual(cfg.config_hash(c), cfg.config_hash(cfg.load()))
        self.assertEqual(cfg.config_hash(cfg.load(None, ['name=x'])), cfg.config_hash(cfg.load()))


if __name__ == '__main__':
    unittest.main()
