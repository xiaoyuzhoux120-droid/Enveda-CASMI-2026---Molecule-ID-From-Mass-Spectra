"""Method-independent per-molecule features and grouped error tables/plots.

Features use the truth only for *analysis* (e.g. whether the true structure was in
the library mass window); they are computed after ranking and never reach a method.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import Descriptors

from baseline import ADDUCT_MASS, formula_mass
from casmi_exp.methods import center_info, smiles_key
from casmi_exp.metrics import bootstrap_ci

GROUPS = ['n_spectra_bin', 'adduct_primary', 'adduct_support', 'center_status_legacy', 'ionization_mode', 'instrument_primary',
          'mass_bin', 'peaks_bin', 'window_candidates_bin', 'truth_in_window', 'center_error_bin',
          'query_source', 'confidence_bin', 'margin_bin']


def library_masses(library_path):
    table = pq.read_table(library_path, columns=['inchikey14', 'molecular_formula']).to_pandas()
    table = table.drop_duplicates()
    table['mass'] = table.molecular_formula.map(formula_mass)
    table = table[np.isfinite(table.mass)]
    by_key = table.groupby('inchikey14').mass.apply(lambda s: sorted(set(s))).to_dict()
    pairs = table.drop_duplicates(['inchikey14', 'mass']).sort_values('mass')
    return by_key, pairs.mass.to_numpy(), pairs.inchikey14.to_numpy()


def _bin(values, edges, labels):
    return pd.cut(values, edges, labels=labels, right=False).astype(str)


def features(queries, truth, library_path, ppm=35.0, min_delta=.006):
    by_key, masses, keys = library_masses(library_path) if library_path else ({}, np.array([]), np.array([]))
    truth_mass = {}
    for r in truth.itertuples():
        key = smiles_key(r.normalized_smiles)
        if key is None:
            continue
        truth_mass[r.molecule_id] = Descriptors.ExactMolWt(Chem.MolFromSmiles(r.normalized_smiles))
    rows = []
    source = dict(zip(truth.molecule_id, truth.query_source))
    truth_key = dict(zip(truth.molecule_id, truth.inchikey14))
    for mid, group in queries.groupby('molecule_id', sort=False):
        legacy = center_info(group)
        extended = center_info(group, 'extended')
        center = legacy['center'] if legacy['center'] is not None else extended['center']
        supported = group.adduct.isin(ADDUCT_MASS.keys())
        n_window, in_window = 0, 0
        if center is not None and len(masses):
            delta = max(center * ppm * 1e-6, min_delta)
            lo, hi = np.searchsorted(masses, center - delta), np.searchsorted(masses, center + delta, side='right')
            window = set(keys[lo:hi])
            n_window = len(window)
            in_window = int(truth_key[mid] in window)
        tm = truth_mass.get(mid)
        rows.append({'molecule_id': mid, 'n_spectra': len(group),
                     'adduct_primary': group.adduct.mode().iat[0] if group.adduct.notna().any() else '<missing>',
                     'adduct_support': 'all' if supported.all() else 'none' if not supported.any() else 'partial',
                     'ionization_mode': '/'.join(sorted(set(group.ionization_mode.dropna().astype(str)))) or '<missing>',
                     'instrument_primary': group.instrument_type.mode().iat[0] if group.instrument_type.notna().any() else '<missing>',
                     'center_mass': center if center is not None else np.nan,
                     'center_status_legacy': legacy['status'], 'center_status_extended': extended['status'],
                     'mean_peaks': float(np.mean([len(x) if x is not None else 0 for x in group.ms2_mzs])),
                     'truth_in_library': int(truth_key[mid] in by_key), 'truth_in_window': in_window,
                     'window_candidates': n_window,
                     'center_error_ppm': abs(center - tm) / tm * 1e6 if center is not None and tm else np.nan,
                     'query_source': source.get(mid, '<unknown>')})
    f = pd.DataFrame(rows)
    f['n_spectra_bin'] = _bin(f.n_spectra, [1, 2, 3, 5, 9, np.inf], ['1', '2', '3-4', '5-8', '9+'])
    f['mass_bin'] = _bin(f.center_mass.fillna(-1), [-np.inf, 0, 200, 300, 400, 600, np.inf],
                         ['no_center', '<200', '200-300', '300-400', '400-600', '600+'])
    f['peaks_bin'] = _bin(f.mean_peaks, [0, 5, 10, 20, 50, np.inf], ['<5', '5-10', '10-20', '20-50', '50+'])
    f['window_candidates_bin'] = _bin(f.window_candidates, [0, 1, 2, 6, 21, 101, np.inf],
                                      ['0', '1', '2-5', '6-20', '21-100', '100+'])
    f['center_error_bin'] = _bin(f.center_error_ppm.fillna(1e9), [0, 5, 15, 35, 1e8, np.inf],
                                 ['<5ppm', '5-15ppm', '15-35ppm', '>35ppm', 'no_center'])
    return f


def add_score_bins(frame):
    frame['confidence_bin'] = _bin(frame.top_score.fillna(-1), [-np.inf, 0, .3, .5, .65, .8, .9, np.inf],
                                   ['no_score', '<0.3', '0.3-0.5', '0.5-0.65', '0.65-0.8', '0.8-0.9', '0.9+'])
    margin = frame.margin.where(frame.margin.notna() | frame.top_score.isna(), np.inf)  # one candidate
    frame['margin_bin'] = _bin(margin.fillna(-1), [-np.inf, 0, 1e-12, .02, .1, 1e9, np.inf],
                               ['no_score', 'tie', '<0.02', '0.02-0.1', '0.1+', 'single_candidate'])
    return frame


BIN_ORDER = {
    'n_spectra_bin': ['1', '2', '3-4', '5-8', '9+'],
    'mass_bin': ['no_center', '<200', '200-300', '300-400', '400-600', '600+'],
    'peaks_bin': ['<5', '5-10', '10-20', '20-50', '50+'],
    'window_candidates_bin': ['0', '1', '2-5', '6-20', '21-100', '100+'],
    'center_error_bin': ['<5ppm', '5-15ppm', '15-35ppm', '>35ppm', 'no_center'],
    'confidence_bin': ['no_score', '<0.3', '0.3-0.5', '0.5-0.65', '0.65-0.8', '0.8-0.9', '0.9+'],
    'margin_bin': ['no_score', 'tie', '<0.02', '0.02-0.1', '0.1+', 'single_candidate'],
    'adduct_support': ['all', 'partial', 'none'], 'truth_in_window': ['1', '0'],
}


def grouped(frame, repetitions=500, seed=42, skip_constant=True):
    out = []
    for column in GROUPS:
        if column not in frame:
            continue
        values = frame[column].astype(str)
        if skip_constant and values.nunique() < 2:
            continue
        order = BIN_ORDER.get(column, [])
        parts = sorted(frame.groupby(values), key=lambda kv: (order.index(kv[0]) if kv[0] in order else len(order), kv[0]))
        for value, part in parts:
            ci = bootstrap_ci(part.reciprocal_rank, repetitions, seed)
            out.append({'group': column, 'value': value, 'molecules': len(part),
                        'share': len(part) / len(frame), 'mrr': part.reciprocal_rank.mean(),
                        'mrr_ci_low': ci[0], 'mrr_ci_high': ci[1], 'top1': part.top1.mean(),
                        'top10': part.top10.mean(), 'not_found': 1 - part.top25.mean() if 'top25' in part else np.nan,
                        'truth_in_window': part.truth_in_window.mean() if 'truth_in_window' in part else np.nan,
                        # share of the total MRR gap (1 - MRR) contributed by this group
                        'loss_share': (1 - part.reciprocal_rank).sum() / max((1 - frame.reciprocal_rank).sum(), 1e-12)})
    return pd.DataFrame(out)


def failure_modes(frame):
    """Mutually exclusive top-level error classes per molecule."""
    def classify(r):
        if r.get('center_status_legacy') == 'unparseable' and r['rank'] == 0:
            return 'unsupported_adduct'
        if not r.get('truth_in_library', 1) and r['rank'] == 0:
            return 'structure_not_in_library'
        if not r.get('truth_in_window', 1) and r['rank'] == 0:
            return 'outside_mass_window'
        if r['rank'] == 1:
            return 'correct_top1'
        if r['rank'] > 1:
            return 'ranked_2_to_25'
        return 'in_window_not_ranked'
    frame['failure_mode'] = [classify(r) for r in frame.to_dict('records')]
    return frame


def write(frame, run_dir, plots=True):
    run_dir = Path(run_dir)
    table = grouped(frame)
    table.to_csv(run_dir / 'error_groups.csv', index=False)
    modes = frame.failure_mode.value_counts().rename_axis('failure_mode').reset_index(name='molecules')
    modes['share'] = modes.molecules / len(frame)
    modes.to_csv(run_dir / 'failure_modes.csv', index=False)
    if plots:
        from casmi_exp.plots import group_panels, rank_histogram
        group_panels(table, run_dir / 'plots' / 'error_groups.png', title=run_dir.name)
        rank_histogram(frame, run_dir / 'plots' / 'rank_distribution.png', title=run_dir.name)
    return table
