"""Frozen-recipe wrapper: isolation guard, provenance, shared query set (SYNTHETIC)."""
import json
import tempfile
import unittest
from pathlib import Path

from casmi_exp import config as cfg
from casmi_exp.neural import check_isolation, load_recipe
from casmi_exp.neural_smoke import build
from casmi_exp.runner import execute
from casmi_exp.synthetic import generate


class NeuralRecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.data = root / 'data_synthetic'
        generate(cls.data, seed=4, molecules=300, test_molecules=10, decoys=40)
        cls.recipes = build(cls.data, root / 'smoke_synthetic', epochs=1, seconds=120, threads=2)
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def config(self, recipe, split='holdout', method='neural_recipe'):
        return cfg.load(None, [f'data.train={json.dumps(str(self.data / "train.parquet"))}',
                               f'data.external_structures={json.dumps(str(self.data / "coconut_structures.parquet"))}',
                               f'output_root={json.dumps(str(self.root / "runs"))}',
                               f'protocol.split="{split}"', 'protocol.max_query_molecules=25',
                               'metrics.bootstrap=10', 'analysis.plots=false', f'method.name="{method}"',
                               f'method.params={json.dumps({"recipe": recipe} if recipe else {})}'])

    def test_recipe_formats_and_hashes(self):
        selection = load_recipe(self.recipes['selection'])
        deployment = load_recipe(self.recipes['deployment'])
        self.assertEqual((selection['format'], deployment['format']), ('selection', 'deployment'))
        self.assertEqual(selection['checkpoints'][0]['sha256'], self.recipes['checkpoint_sha256'])
        self.assertEqual(selection['training_splits'], ['train'])
        self.assertEqual(deployment['training_splits'], ['train', 'dev'])  # conservative default
        for key in ['preprocessing_sha256', 'config_sha256']:
            self.assertEqual(len(selection['checkpoints'][0][key]), 64)

    def test_checksum_mismatch_and_missing_checkpoint(self):
        recipe = json.loads(Path(self.recipes['selection']).read_text())
        bad = Path(self.recipes['selection']).with_name('bad.json')
        bad.write_text(json.dumps(dict(recipe, checkpoint_sha256s=['0' * 64])))
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            load_recipe(bad)
        bad.write_text(json.dumps(dict(recipe, checkpoints=['missing/model.pt'], checkpoint_sha256s=None)))
        with self.assertRaisesRegex(FileNotFoundError, 'not in the repository'):
            load_recipe(bad)

    def test_isolation_guard(self):
        info = load_recipe(self.recipes['selection'])
        from casmi_ml.data import split_key
        keys = [f'K{i:013d}' for i in range(200)]
        train_keys = {k for k in keys if split_key(k) == 'train'}
        with self.assertRaisesRegex(ValueError, 'training split'):
            check_isolation(train_keys, info, self.data / 'train.parquet')
        with self.assertRaisesRegex(ValueError, 'training split'):
            execute(self.config(self.recipes['selection'], split='train'), 'leak')

    def test_same_queries_as_retrieval_and_provenance(self):
        _, neural, _ = execute(self.config(self.recipes['selection']), 'neural')
        _, retrieval, _ = execute(self.config(None, method='retrieval'), 'retrieval')
        self.assertEqual(neural['data_stats']['query_set_sha256'], retrieval['data_stats']['query_set_sha256'])
        self.assertEqual(neural['summary']['molecules'], retrieval['summary']['molecules'])
        self.assertEqual(neural['isolation']['training_splits'], ['train'])
        self.assertNotIn('train', neural['isolation']['query_molecules_by_casmi_ml_split'])
        self.assertEqual(neural['method_provenance']['checkpoints'][0]['sha256'], self.recipes['checkpoint_sha256'])
        _, deployed, _ = execute(self.config(self.recipes['deployment']), 'deployed')
        self.assertEqual(deployed['method_provenance']['format'], 'deployment')


if __name__ == '__main__':
    unittest.main()
