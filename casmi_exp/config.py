"""Experiment configuration: JSON files with defaults, dotted overrides and a stable hash."""
import copy
import hashlib
import json
from pathlib import Path

DEFAULTS = {
    'name': 'unnamed',
    'seed': 42,
    'data': {
        'train': 'data/train.parquet',
        'external_structures': 'external/coconut_structures.parquet',
        # test protocol only: labelled synthetic test set
        'test': None, 'test_labels': None,
    },
    'protocol': {
        # known: other spectra of the query molecule may stay in the library.
        # unknown: every spectrum of every query molecule is removed (class-2 proxy).
        # labelled_test: score test.parquet against test_labels.parquet (synthetic only).
        'kind': 'known',
        'split': 'dev',               # dev | holdout | all  (casmi_ml.data.split_key hash)
        'query_source': None,         # e.g. enveda-np-examples (as improved.py)
        'exclude_source_from_library': None,
        'exclude_identical_copies': True,  # drop byte-identical query copies from library
        'max_query_molecules': 300,
        'max_spectra_per_molecule': None,
        # known protocol without query_source: share of a molecule's spectra used as
        # queries (at least one query, at least one spectrum left as reference)
        'known_query_fraction': 0.5,
    },
    'method': {'name': 'retrieval', 'params': {}},
    'metrics': {'k': 25, 'bootstrap': 1000},
    'analysis': {'plots': True},
    'output_root': 'artifacts/exp_runs',
    'ablation': {'grid': {}, 'select_on': 'dev', 'confirm_on': 'holdout', 'metric': 'mrr'},
}


def deep_merge(base, update):
    out = copy.deepcopy(base)
    for key, value in (update or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def parse_value(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def set_dotted(config, dotted, value):
    node = config
    parts = dotted.split('.')
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def load(path=None, overrides=()):
    config = deep_merge(DEFAULTS, json.loads(Path(path).read_text()) if path else {})
    for item in overrides:
        key, _, value = item.partition('=')
        if not _:
            raise ValueError(f'Override must be key=value: {item}')
        set_dotted(config, key, parse_value(value))
    return config


def config_hash(config):
    relevant = {k: v for k, v in config.items() if k not in ('output_root', 'name', 'ablation', 'analysis')}
    return hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()[:10]
