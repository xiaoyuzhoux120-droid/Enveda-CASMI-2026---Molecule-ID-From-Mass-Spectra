"""Run one configured experiment, a one-factor ablation, a suite, or a comparison."""
import copy
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from casmi_exp import analysis, config as cfg, data, methods, metrics
from casmi_exp.runlog import Timer, append_log, data_kind, environment, kind_directory, seed_everything, write_json


def query_set_hash(queries):
    """Identity of the evaluated query set (ids, precursor, peaks) for cross-method checks."""
    import hashlib
    h = hashlib.sha256()
    for r in queries.sort_values(['molecule_id', 'precursor_mz'], kind='stable').itertuples():
        h.update(f'{r.molecule_id}|{r.precursor_mz}|{r.adduct}|'.encode())
        h.update(data.signature(r.ms2_mzs if r.ms2_mzs is not None else [],
                                r.ms2_normalized_intensities if r.ms2_normalized_intensities is not None else []))
    return h.hexdigest()


def execute(config, label=None, keep_work=False):
    seed_everything(config['seed'])
    started = time.perf_counter()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    chash = cfg.config_hash(config)
    run_id = f"{stamp}_{label or config['name']}_{chash}"
    kind = data_kind(config['data']['train'])
    for extra in ('test', 'external_structures'):
        path = config['data'].get(extra)
        if path and Path(path).exists() and (Path(path).parent / 'SYNTHETIC.json').exists() != (kind == 'synthetic'):
            raise ValueError(f'data.{extra} ({path}) and data.train ({config["data"]["train"]}) mix real and synthetic data')
    log_root = kind_directory(config['output_root'], kind)
    run_dir = log_root / run_id
    suffix = 1
    while run_dir.exists():  # same label within one second
        suffix += 1
        run_dir = log_root / f'{run_id}-{suffix}'
    run_id = run_dir.name
    run_dir.mkdir(parents=True)
    write_json(run_dir / 'config.resolved.json', config)
    env = environment(config)
    write_json(run_dir / 'environment.json', env)
    timer = Timer()
    protocol = config['protocol']
    with timer.stage('build_queries_and_library'):
        if protocol['kind'] == 'labelled_test':
            queries, truth = data.labelled_test(config['data']['test'], config['data']['test_labels'])
            library_path, stats = Path(config['data']['train']), {'query_molecules': len(truth)}
        else:
            queries, truth, library_path, stats = data.build(config['data']['train'], protocol,
                                                             config['seed'], run_dir / 'work')
    problems = methods.query_problems(queries)
    if problems:
        if protocol.get('bad_rows', 'error') != 'drop':
            sample = problems[:5]
            raise ValueError(f'{len(problems)} malformed query rows (first: {sample}); fix the data or set '
                             'protocol.bad_rows="drop" to remove them for every method alike')
        queries = queries.drop(index=[p['row'] for p in problems]).reset_index(drop=True)
        pd.DataFrame(problems).to_csv(run_dir / 'dropped_query_rows.csv', index=False)
    stats['dropped_query_rows'] = len(problems)
    stats['query_set_sha256'] = query_set_hash(queries)
    method = config['method']
    isolation = None
    if method['name'] == 'neural_recipe':
        from casmi_exp.neural import check_isolation
        with timer.stage('isolation_check'):
            isolation = check_isolation(set(truth.inchikey14), method.get('params', {}).get('recipe'),
                                        config['data']['train'], protocol.get('split'))
    with timer.stage('rank'):
        predictions, method_info = methods.run_with_info(method['name'], queries, library_path,
                                                         config['data'].get('external_structures'),
                                                         method.get('params'))
    with timer.stage('metrics_and_analysis'):
        k = config['metrics']['k']
        per = metrics.per_molecule(predictions, truth, k)
        feats = analysis.features(queries, truth, library_path,
                                  method.get('params', {}).get('ppm', 35.0))
        per = per.merge(feats, on='molecule_id', how='left')
        per = analysis.failure_modes(analysis.add_score_bins(per))
        summary = metrics.summarize(per, k, config['metrics']['bootstrap'], config['seed'])
        per.to_csv(run_dir / 'per_molecule.csv', index=False)
        pd.DataFrame({'molecule_id': list(predictions),
                      'ranked_keys': [';'.join(str(r[0]) for r in v[:k]) for v in predictions.values()]}
                     ).to_csv(run_dir / 'predictions_keys.csv', index=False)
        analysis.write(per, run_dir, config['analysis'].get('plots', True))
    runtime = time.perf_counter() - started
    result = {'run_id': run_id, 'label': label or config['name'], 'data_kind': env['data_kind'],
              'summary': summary, 'data_stats': stats, 'timings_s': timer.stages,
              'method_provenance': method_info, 'isolation': isolation,
              'runtime_s': round(runtime, 3), 'config_hash': chash}
    write_json(run_dir / 'metrics.json', result)
    if not keep_work and (run_dir / 'work').exists():
        shutil.rmtree(run_dir / 'work')
    ci = summary['mrr_ci95']
    append_log(log_root, {
        'run_id': run_id, 'started_utc': stamp, 'name': label or config['name'], 'method': method['name'],
        'params': json.dumps(method.get('params', {}), sort_keys=True), 'protocol': protocol['kind'],
        'split': protocol.get('split'), 'data_kind': env['data_kind'], 'molecules': summary['molecules'],
        'mrr': round(summary['mrr'], 5), 'mrr_ci_low': round(ci[0], 5), 'mrr_ci_high': round(ci[1], 5),
        'top1': round(summary['top1'], 5), 'top5': round(summary['top5'], 5),
        'top25': round(summary[f'top{k}'], 5),
        'truth_in_library_window': round(summary.get('truth_in_library_window', float('nan')), 5),
        'conditional_mrr': summary.get('conditional_mrr'), 'runtime_s': round(runtime, 2),
        'git_commit': env['git_commit'], 'git_dirty': env['git_dirty'], 'config_hash': chash})
    print(f"[{run_id}] {env['data_kind']} {method['name']} {protocol['kind']}/{protocol.get('split')}: "
          f"MRR@{k}={summary['mrr']:.4f} CI95=[{ci[0]:.4f},{ci[1]:.4f}] top1={summary['top1']:.3f} "
          f"n={summary['molecules']} ({runtime:.1f}s)", flush=True)
    return run_dir, result, per


def ablate(config, label=None, produced=None):
    """One-factor-at-a-time grid on ``select_on``; the single best variant (strictly
    better than the base on the selection metric) is then confirmed once on ``confirm_on``."""
    spec = config['ablation']
    label = label or config['name']
    metric = spec.get('metric', 'mrr')
    rows = []
    produced = {} if produced is None else produced
    def run_variant(c, run_label):  # records every ablation run dir by label
        run_dir, result, per = execute(c, run_label)
        produced[run_label] = str(run_dir)
        return run_dir, result, per

    def variant(overrides, split):
        c = copy.deepcopy(config)
        c['protocol']['split'] = split
        for key, value in overrides.items():
            cfg.set_dotted(c, key, value)
        return c

    base_dir, base, _ = run_variant(variant({}, spec['select_on']), f'{label}-base-{spec["select_on"]}')
    rows.append({'variant': 'base', 'param': None, 'value': None, 'split': spec['select_on'],
                 metric: base['summary'][metric], 'top1': base['summary']['top1'], 'run_id': base['run_id']})
    best = ('base', {}, base['summary'][metric])
    for param, values in spec['grid'].items():
        for value in values:
            name = f'{param.split(".")[-1]}={value}'
            _, result, _ = run_variant(variant({param: value}, spec['select_on']), f'{label}-{name}-{spec["select_on"]}'.replace('/', '_'))
            score = result['summary'][metric]
            rows.append({'variant': name, 'param': param, 'value': json.dumps(value), 'split': spec['select_on'],
                         metric: score, 'top1': result['summary']['top1'], 'run_id': result['run_id']})
            if score > best[2] + 1e-12:
                best = (name, {param: value}, score)
    out = kind_directory(config['output_root'], data_kind(config['data']['train'])) / f'ablation_{label}'
    out.mkdir(parents=True, exist_ok=True)
    confirmation = None
    if spec.get('confirm_on'):
        _, base_c, base_rows = run_variant(variant({}, spec['confirm_on']), f'{label}-base-{spec["confirm_on"]}')
        rows.append({'variant': 'base', 'param': None, 'value': None, 'split': spec['confirm_on'],
                     metric: base_c['summary'][metric], 'top1': base_c['summary']['top1'], 'run_id': base_c['run_id']})
        confirmation = {'selected': best[0], 'selected_overrides': best[1], 'base_confirm': base_c['summary']}
        if best[1]:
            _, sel_c, sel_rows = run_variant(variant(best[1], spec['confirm_on']), f'{label}-{best[0]}-{spec["confirm_on"]}')
            rows.append({'variant': best[0], 'param': next(iter(best[1])), 'value': json.dumps(next(iter(best[1].values()))),
                         'split': spec['confirm_on'], metric: sel_c['summary'][metric],
                         'top1': sel_c['summary']['top1'], 'run_id': sel_c['run_id']})
            confirmation['selected_confirm'] = sel_c['summary']
            confirmation['paired_difference'] = metrics.paired_difference(sel_rows, base_rows)
    table = pd.DataFrame(rows)
    table.to_csv(out / 'ablation.csv', index=False)
    write_json(out / 'ablation.json', {'label': label, 'metric': metric, 'select_on': spec['select_on'],
                                       'confirm_on': spec.get('confirm_on'), 'rows': rows,
                                       'confirmation': confirmation})
    from casmi_exp.plots import ablation_delta
    sel = table[table.split == spec['select_on']]
    ablation_delta(sel, out / 'ablation_delta.png', metric, f'{label}: one-factor ablation on {spec["select_on"]}')
    return table, confirmation


def compare(run_dirs, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary, long = [], []
    kinds = {json.loads((Path(d) / 'metrics.json').read_text())['data_kind'] for d in run_dirs}
    if len(kinds) != 1:
        raise ValueError(f'Refusing to compare runs of different data kinds: {sorted(kinds)}')
    output = kind_directory(output, kinds.pop())
    output.mkdir(parents=True, exist_ok=True)
    for run_dir in map(Path, run_dirs):
        result = json.loads((run_dir / 'metrics.json').read_text())
        s = result['summary']
        summary.append({'label': result['label'], 'run_id': result['run_id'], 'data_kind': result['data_kind'],
                        'molecules': s['molecules'], 'mrr': s['mrr'], 'mrr_ci_low': s['mrr_ci95'][0],
                        'mrr_ci_high': s['mrr_ci95'][1], 'top1': s['top1'], 'top5': s['top5'],
                        'truth_in_library_window': s.get('truth_in_library_window'),
                        'conditional_mrr': s.get('conditional_mrr'), 'tied_at_top': s['tied_at_top'],
                        'runtime_s': result['runtime_s']})
        groups = pd.read_csv(run_dir / 'error_groups.csv')
        groups.insert(0, 'label', result['label'])
        long.append(groups)
    summary = pd.DataFrame(summary)
    long = pd.concat(long, ignore_index=True)
    summary.to_csv(output / 'comparison_summary.csv', index=False)
    long.to_csv(output / 'comparison_groups.csv', index=False)
    wide = long.pivot_table(index=['group', 'value'], columns='label', values='mrr').reset_index()
    wide.to_csv(output / 'comparison_groups_wide.csv', index=False)
    from casmi_exp.plots import compare_groups, compare_methods
    compare_methods(summary, output / 'comparison_mrr.png', 'mrr', 'MRR@25 by run')
    for group in ['adduct_support', 'n_spectra_bin', 'window_candidates_bin', 'query_source', 'confidence_bin']:
        if (long.group == group).any():
            compare_groups(long, group, output / f'comparison_{group}.png')
    return summary


def suite(path, output_root=None):
    spec = json.loads(Path(path).read_text())
    root = output_root or spec.get('output_root', 'artifacts/exp_runs')
    produced = {}
    for item in spec.get('runs', []):
        overrides = [f'{k}={json.dumps(v)}' for k, v in item.get('set', {}).items()]
        c = cfg.load(item['config'], overrides + [f'output_root={json.dumps(root)}'])
        run_dir, _, _ = execute(c, item['label'])
        produced[item['label']] = str(run_dir)
    for item in spec.get('ablations', []):
        overrides = [f'{k}={json.dumps(v)}' for k, v in item.get('set', {}).items()]
        ablate(cfg.load(item['config'], overrides + [f'output_root={json.dumps(root)}']), item['label'], produced)
    for name, labels in spec.get('comparisons', {}).items():
        compare([produced[l] for l in labels], Path(root) / f'compare_{name}')
    kinds = {json.loads((Path(d) / 'metrics.json').read_text())['data_kind'] for d in produced.values()}
    write_json(kind_directory(root, kinds.pop() if len(kinds) == 1 else 'mixed') / 'suite_runs.json', produced)
    return produced
