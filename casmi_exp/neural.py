"""Frozen neural recipes from casmi_ml, evaluated through the unified protocol.

The ranking itself is delegated *unchanged* to the repository's deployment code:

* ``selection`` recipes (``final_selection.json`` style: checkpoints, neural_weight,
  optional ``confidence_guarded``) -> ``casmi_ml.inference.predict``;
* ``deployment`` recipes (``deployment_recipe.json`` style: free_top1/coconut15,
  checkpoint_sha256, optional router/direct ranker/candidate expansion)
  -> ``casmi_ml.secondary_inference.predict``.

The protocol's query rows are written as ``test.parquet`` and its (molecule-isolated)
library as ``train.parquet`` in a private temporary directory, so the neural recipe
sees exactly the same queries, library and external structures as every retrieval
method, and is scored by the same metric.

Molecule isolation is checked by the runner (which alone holds the labels) with
``check_isolation`` before any ranking happens.
"""
import hashlib
import json
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from casmi_ml.data import split_key


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while chunk := handle.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _resolve(path, base):
    path = Path(path)
    if not path.is_absolute() and (Path(base) / path).exists():
        return Path(base) / path
    return path


def _checkpoint_info(path, family='fingerprint'):
    import torch
    if not Path(path).exists():
        raise FileNotFoundError(f'Checkpoint {path} not found. Historical checkpoints are not in the '
                                'repository (see docs/GITHUB_SNAPSHOT.md); restore or retrain them first.')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    result_path = Path(path).parent / 'result.json'
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    manifest = checkpoint.get('data_manifest') or {}
    return {'path': str(path), 'sha256': sha256_file(path), 'family': family,
            'architecture': checkpoint.get('architecture'), 'epoch': checkpoint.get('epoch'),
            'config_sha256': sha256_json(checkpoint.get('config')),
            'preprocessing_sha256': sha256_json(checkpoint.get('preprocessing')),
            'split_seed': manifest.get('split_seed'),
            'final_refit': bool(result.get('final_refit')) or Path(path).parent.name.endswith('_final')}


def load_recipe(path):
    """Normalise both recipe formats and fingerprint every file they depend on."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'Recipe {path} not found')
    recipe = json.loads(path.read_text())
    if 'checkpoints' in recipe:
        fmt = 'selection'
        family = 'fingerprint'
        paths = [_resolve(p, path.parent) for p in recipe['checkpoints']]
        expected = recipe.get('checkpoint_sha256s')
    elif 'checkpoint' in recipe and 'config' in recipe:
        fmt = 'deployment'
        family = recipe.get('encoder_family', 'fingerprint')
        paths = [_resolve(recipe['checkpoint'], path.parent)]
        expected = [recipe['checkpoint_sha256']]
    else:
        raise ValueError(f'{path}: neither a selection (checkpoints) nor a deployment (checkpoint+config) recipe')
    checkpoints = [_checkpoint_info(p, family) for p in paths]
    if expected:
        for info, digest in zip(checkpoints, expected):
            if info['sha256'] != digest:
                raise ValueError(f'Checkpoint checksum mismatch for {info["path"]}')
    if recipe.get('training_splits'):
        splits, basis = list(recipe['training_splits']), 'declared in recipe'
    elif fmt == 'selection':
        refit = any(c['final_refit'] for c in checkpoints)
        splits = ['train', 'dev'] if refit else ['train']
        basis = 'final refit (train+dev)' if refit else 'casmi_ml.training: train split, dev for early stopping'
    else:
        # Deployment experiments sampled several cohorts; without a declaration,
        # treat train and dev as used and accept holdout queries only.
        splits, basis = ['train', 'dev'], 'conservative default for deployment recipes'
    seeds = {c['split_seed'] for c in checkpoints}
    return {'path': str(path), 'format': fmt, 'family': family, 'recipe_sha256': sha256_file(path),
            'recipe': recipe, 'checkpoints': checkpoints, 'training_splits': splits,
            'training_splits_basis': basis, 'selection_splits': recipe.get('selection_splits', ['dev']),
            'split_seeds': sorted(s for s in seeds if s is not None), 'unknown_split_seed': None in seeds}


def np_diagnostic_keys(train_path, source='enveda-np-examples'):
    table = pq.read_table(train_path, columns=['inchikey14', 'ingest_lib']).to_pandas()
    return set(table.loc[table.ingest_lib == source, 'inchikey14'])


def check_isolation(truth_keys, recipe, train_path, query_split=None):
    """Refuse query molecules that the recipe's checkpoints could have trained on.

    casmi_ml assigns molecules by SHA256("42:"+inchikey14) and moves every
    enveda-np-examples molecule to 'diagnostic' (never trained on); the same rule
    is recomputed here against the protocol's own train file.
    """
    info = load_recipe(recipe) if not isinstance(recipe, dict) else recipe
    if info['unknown_split_seed'] and not info['recipe'].get('training_splits'):
        raise ValueError('A checkpoint lacks data_manifest.split_seed; declare "training_splits" in the recipe '
                         'to state which casmi_ml splits it was trained on')
    if any(seed != 42 for seed in info['split_seeds']):
        raise ValueError(f'Unsupported split seed(s) {info["split_seeds"]}; only the 42 hash split is known')
    diagnostics = np_diagnostic_keys(train_path)
    splits = {key: split_key(key, diagnostics) for key in truth_keys}
    leaked = sorted(k for k, s in splits.items() if s in info['training_splits'])
    if leaked:
        raise ValueError(f'{len(leaked)} of {len(splits)} query molecules fall in the checkpoint training '
                         f'split(s) {info["training_splits"]} ({info["training_splits_basis"]}); '
                         'use protocol.split="holdout" or a query source excluded from training')
    counts = pd.Series(list(splits.values())).value_counts().to_dict()
    return {'training_splits': info['training_splits'], 'basis': info['training_splits_basis'],
            'query_molecules_by_casmi_ml_split': {k: int(v) for k, v in counts.items()},
            'query_split_used_for_selection': bool(query_split in info['selection_splits']),
            'checked_molecules': len(splits)}


def neural_recipe(queries, library_path, external_path=None, recipe=None, **_):
    if not recipe:
        raise ValueError('method.params.recipe is required')
    if not external_path or not Path(external_path).exists():
        raise FileNotFoundError(f'External structure file {external_path} is required by neural recipes')
    info = load_recipe(recipe)
    with tempfile.TemporaryDirectory(prefix='casmi_neural_') as tmp:
        tmp = Path(tmp)
        (tmp / 'train.parquet').symlink_to(Path(library_path).resolve())
        queries.to_parquet(tmp / 'test.parquet', index=False)
        output = tmp / 'submission.csv'
        if info['format'] == 'selection':
            from casmi_ml.inference import predict
        else:
            from casmi_ml.secondary_inference import predict
        predict(info['path'], tmp, external_path, output)
        frame = pd.read_csv(output)
        report_path = Path(str(output) + '.report.json')
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
    from casmi_exp.methods import _from_strings
    predictions = _from_strings(dict(zip(frame.molecule_id, frame.smiles)))
    provenance = {k: v for k, v in info.items() if k != 'recipe'}
    provenance['recipe_config_sha256'] = sha256_json(info['recipe'])
    provenance['deployment_report'] = {k: v for k, v in report.items() if k not in ('peak_rss_mib',)}
    return predictions, provenance
