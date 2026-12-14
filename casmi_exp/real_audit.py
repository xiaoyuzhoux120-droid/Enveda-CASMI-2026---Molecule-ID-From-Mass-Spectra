"""One-command real-data audit + offline validation (no predictions on the test set).

    python -m casmi_exp real-audit --data-dir data --external external/coconut_structures.parquet

1. offline_audit: presence, schema, hashes, malformed rows, duplicate-spectrum leakage,
   known/unknown indicators, adduct vocabulary, structure keys, sort fingerprints.
2. offline validation on train.parquet only, via the unified runner: known/dev and
   unknown/dev with legacy methods, NP-source protocol with and without identical-copy
   removal, legacy_hybrid default vs deterministic (ranking-change comparison), and
   optional frozen neural recipes on holdout queries (isolation-checked).

Results go to <out-root>/real/audit_<UTC> for real data. Synthetic data is refused
unless --synthetic-smoke is given; then everything goes to <out-root>/synthetic/.
"""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from casmi_exp import config as cfg
from casmi_exp import offline_audit
from casmi_exp.metrics import paired_difference
from casmi_exp.runlog import data_kind, kind_directory, write_json


def _plan(max_molecules, recipes):
    known = {'kind': 'known', 'split': 'dev', 'max_query_molecules': max_molecules}
    unknown = {'kind': 'unknown', 'split': 'dev', 'max_query_molecules': max_molecules}
    np_known = {'kind': 'known', 'split': 'all', 'query_source': 'enveda-np-examples',
                'exclude_source_from_library': 'enveda-np-examples', 'max_query_molecules': max_molecules}
    plan = [
        ('known-legacy_consensus', known, 'legacy_consensus', {}),
        ('known-legacy_hybrid', known, 'legacy_hybrid', {}),
        ('known-legacy_hybrid-deterministic', known, 'legacy_hybrid', {'deterministic': True}),
        ('unknown-legacy_hybrid', unknown, 'legacy_hybrid', {}),
        ('unknown-legacy_hybrid-deterministic', unknown, 'legacy_hybrid', {'deterministic': True}),
        ('np-copies_removed-legacy_consensus', dict(np_known, exclude_identical_copies=True), 'legacy_consensus', {}),
        ('np-copies_kept-legacy_consensus', dict(np_known, exclude_identical_copies=False), 'legacy_consensus', {}),
    ]
    for i, recipe in enumerate(recipes or []):
        for name, proto in [('known', known), ('unknown', unknown)]:
            plan.append((f'{name}-holdout-legacy_hybrid-for-neural{i}', dict(proto, split='holdout'), 'legacy_hybrid', {}))
            plan.append((f'{name}-holdout-neural{i}', dict(proto, split='holdout'), 'neural_recipe', {'recipe': recipe}))
    return plan


def _ranking_changes(dir_a, dir_b):
    a = pd.read_csv(Path(dir_a) / 'predictions_keys.csv').set_index('molecule_id').ranked_keys.fillna('')
    b = pd.read_csv(Path(dir_b) / 'predictions_keys.csv').set_index('molecule_id').ranked_keys.fillna('')
    a, b = a.align(b)
    return {'molecules': int(len(a)), 'full_list_changed': int((a != b).sum()),
            'top1_changed': int((a.str.split(';').str[0] != b.str.split(';').str[0]).sum()),
            'candidate_set_changed': int(sum(set(x.split(';')) != set(y.split(';')) for x, y in zip(a, b)))}


def run(data_dir='data', external='external/coconut_structures.parquet', out_root='reports/audit',
        max_molecules=300, validation=True, recipes=(), synthetic_smoke=False, hash_limit=None, seed=42):
    from casmi_exp.runner import execute
    files = offline_audit.locate_inputs(data_dir, external, search_kaggle=False)
    kind = data_kind(files['train'])
    if kind == 'synthetic' and not synthetic_smoke:
        raise ValueError(f'{files["train"]} is marked SYNTHETIC; real-audit is for competition data. '
                         'Use --synthetic-smoke to exercise the pipeline (results go to a synthetic directory).')
    if kind == 'real' and synthetic_smoke:
        raise ValueError('--synthetic-smoke given but the data is not marked synthetic')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    root = kind_directory(out_root, kind) / f'audit_{stamp}'
    root.mkdir(parents=True, exist_ok=False)
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or None
    dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'],
                                capture_output=True, text=True).stdout.strip())
    manifest = {'data_kind': kind, 'inputs': {k: str(v) for k, v in files.items()}, 'git_commit': commit,
                'git_dirty': dirty, 'max_query_molecules': max_molecules, 'recipes': list(recipes or []),
                'validation': validation, 'note': 'No test-set predictions are produced or submitted.'}
    write_json(root / 'audit_manifest.json', manifest)
    audit = offline_audit.run(data_dir, external, root / 'offline_audit', hash_limit, search_kaggle=False)
    summary = {'offline_audit': str(root / 'offline_audit' / 'audit.json')}
    if validation:
        produced = {}
        for label, protocol, method, params in _plan(max_molecules, recipes):
            config = cfg.load(None, [f'seed={seed}', f'data.train={json.dumps(str(files["train"]))}',
                                     f'data.external_structures={json.dumps(str(files["external"]))}',
                                     f'output_root={json.dumps(str(root / "runs"))}',
                                     f'method.name={json.dumps(method)}', f'method.params={json.dumps(params)}',
                                     'protocol.bad_rows="drop"'])
            config['protocol'].update(protocol)
            try:
                run_dir, result, _ = execute(config, label)
            except Exception as error:  # record and continue with the remaining checks
                produced[label] = {'error': f'{type(error).__name__}: {error}'}
                continue
            produced[label] = {'run_dir': str(run_dir), 'mrr': result['summary']['mrr'],
                               'mrr_ci95': result['summary']['mrr_ci95'], 'top1': result['summary']['top1'],
                               'molecules': result['summary']['molecules'],
                               'query_set_sha256': result['data_stats']['query_set_sha256']}
        comparisons = {}

        def both(a, b):
            return 'run_dir' in produced.get(a, {}) and 'run_dir' in produced.get(b, {})
        for split in ['known', 'unknown']:
            a, b = f'{split}-legacy_hybrid', f'{split}-legacy_hybrid-deterministic'
            if both(a, b):
                comparisons[f'determinism_{split}'] = {
                    **_ranking_changes(produced[a]['run_dir'], produced[b]['run_dir']),
                    'mrr_difference_deterministic_minus_default': paired_difference(
                        pd.read_csv(Path(produced[b]['run_dir']) / 'per_molecule.csv'),
                        pd.read_csv(Path(produced[a]['run_dir']) / 'per_molecule.csv'))}
        a, b = 'np-copies_kept-legacy_consensus', 'np-copies_removed-legacy_consensus'
        if both(a, b):
            comparisons['np_copy_leak_kept_minus_removed'] = paired_difference(
                pd.read_csv(Path(produced[a]['run_dir']) / 'per_molecule.csv'),
                pd.read_csv(Path(produced[b]['run_dir']) / 'per_molecule.csv'))
        summary.update(validation_runs=produced, comparisons=comparisons)
    write_json(root / 'audit_summary.json', summary)
    (root / 'REAL_AUDIT.md' if kind == 'real' else root / 'SYNTHETIC_SMOKE_AUDIT.md').write_text(
        _markdown(kind, manifest, audit, summary))
    return root, summary


def _markdown(kind, manifest, audit, summary):
    title = 'Real-data offline audit' if kind == 'real' else 'SYNTHETIC smoke of the real-data audit (not real results)'
    lines = [f'# {title}', '', f"- git commit: {manifest['git_commit']} (dirty: {manifest['git_dirty']})",
             f"- inputs: {manifest['inputs']}", '', '## Offline audit', '',
             offline_audit.summary_markdown(audit).split('\n', 2)[2], '## Offline validation (train.parquet only)', '']
    for label, row in summary.get('validation_runs', {}).items():
        if 'error' in row:
            lines.append(f'- {label}: ERROR {row["error"]}')
        else:
            lines.append(f"- {label}: MRR@25 {row['mrr']:.4f} CI95 [{row['mrr_ci95'][0]:.4f}, {row['mrr_ci95'][1]:.4f}], "
                         f"top1 {row['top1']:.3f}, n={row['molecules']}, queries {row['query_set_sha256'][:12]}")
    for name, value in summary.get('comparisons', {}).items():
        lines.append(f'- {name}: {json.dumps(value, default=str)}')
    lines.append('')
    return '\n'.join(lines)
