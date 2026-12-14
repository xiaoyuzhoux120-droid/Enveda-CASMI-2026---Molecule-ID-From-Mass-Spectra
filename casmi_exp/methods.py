"""Ranking methods: wrappers around the repository's existing baselines, plus a
parameterised retrieval ranker used for ablations.

Every method receives only test-shaped query rows and a library parquet path and
returns ``{molecule_id: [(inchikey14_or_None, smiles, score_or_None), ...]}``.
"""
import math
import re
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from scipy import sparse

import baseline
import consensus
import hybrid
import improved
from baseline import ADDUCT_MASS, formula_mass

RDLogger.DisableLog('rdApp.*')
ELECTRON = 0.000548579909
PROTON = 1.007276466621
_KEY_CACHE = {}


def smiles_key(smiles):
    """2D identity used for scoring: first InChIKey block from the predicted SMILES."""
    if smiles not in _KEY_CACHE:
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
        _KEY_CACHE[smiles] = Chem.MolToInchiKey(mol)[:14] if mol is not None and mol.GetNumAtoms() else None
    return _KEY_CACHE[smiles]


def _targets(queries, table=None):
    masses = []
    for _, group in queries.groupby('molecule_id', sort=False):
        center = center_mass(group, table)
        if center:
            masses.append(center)
    return np.asarray(masses)


def _from_strings(predictions):
    return {mid: [(smiles_key(s), s, None) for s in text.split(';') if s] for mid, text in predictions.items()}


# ---------------------------------------------------------------- adducts
ADDUCT_RE = re.compile(r'^\[(\d*)M((?:[+-][A-Za-z0-9]+)*)\](\d*)([+-])$')
SPECIAL = {'H': 1.00782503223, 'NH4': 18.03437413, 'HCOO': 44.99765396, 'CH3COO': 59.01330402,
           'ACN': 41.02654910, 'FA': 46.00547930, 'Hac': 60.02113406, 'HAc': 60.02113406}


def parse_adduct(text):
    """Neutral-mass function for adduct strings such as [M+H-H2O]+, [M-2H]2- or [2M+Na]+.

    Returns None (never a silent 0) when the string cannot be parsed reliably: no
    brackets, no charge sign, unknown element/group, or a zero multiplier/charge.
    """
    match = ADDUCT_RE.match(text.strip()) if isinstance(text, str) else None
    if not match:
        return None
    multiplier = int(match.group(1) or 1)
    charge = int(match.group(3) or 1)
    if multiplier < 1 or charge < 1:
        return None
    sign = 1 if match.group(4) == '+' else -1
    total = 0.0
    consumed = ''
    for op, count, name in re.findall(r'([+-])(\d*)([A-Za-z][A-Za-z0-9]*)', match.group(2)):
        consumed += op + count + name
        mass = SPECIAL.get(name)
        if mass is None:
            mass = formula_mass(name)
        if mass is None or not np.isfinite(mass):
            return None
        total += (1 if op == '+' else -1) * int(count or 1) * mass
    if consumed != match.group(2):
        return None
    return lambda mz: (mz * charge - total + sign * charge * ELECTRON) / multiplier


def neutral_mass(precursor, adduct, table=None):
    try:
        precursor = float(precursor)
    except (TypeError, ValueError):
        return math.nan
    if not np.isfinite(precursor) or precursor <= 0:
        return math.nan
    if table == 'extended':
        fn = parse_adduct(adduct)
        value = fn(precursor) if fn else math.nan
    else:
        value = precursor - ADDUCT_MASS.get(adduct, math.nan) if isinstance(adduct, str) else math.nan
    return value if np.isfinite(value) and value > 0 else math.nan


def center_info(group, table=None, ppm=35.0, min_delta=0.006):
    """Median neutral mass plus an explicit status, never a silent 0.

    status: ok (every spectrum gave a mass), partial (some did not), unparseable
    (none did: center is None), inconsistent (usable masses disagree by more than
    the candidate window; the median is still returned).
    """
    values = np.asarray([neutral_mass(r.precursor_mz, r.adduct, table) for r in group.itertuples()], dtype=float)
    used = values[np.isfinite(values)]
    info = {'center': None, 'status': 'unparseable', 'used': int(len(used)), 'total': int(len(values)),
            'unparsed_adducts': sorted({str(r.adduct) for r, v in zip(group.itertuples(), values)
                                        if not np.isfinite(v)})}
    if not len(used):
        return info
    center = float(np.median(used))
    info['center'] = center
    if used.max() - used.min() > 2 * max(center * ppm * 1e-6, min_delta):
        info['status'] = 'inconsistent'
    else:
        info['status'] = 'ok' if len(used) == len(values) else 'partial'
    return info


def center_mass(group, table=None):
    return center_info(group, table)['center']


def query_problems(queries):
    """Rows that legacy code cannot process safely (it may raise or misuse them)."""
    problems = []
    for r in queries.itertuples():
        mz, it = r.ms2_mzs, r.ms2_normalized_intensities
        n_mz = 0 if mz is None else len(mz)
        n_it = 0 if it is None else len(it)
        issue = None
        if mz is None or it is None or not n_mz:
            issue = 'missing_peaks'
        elif n_mz != n_it:
            issue = 'peak_length_mismatch'
        elif r.precursor_mz is None or not np.isfinite(float(r.precursor_mz)):
            issue = 'missing_precursor'
        if issue:
            problems.append({'molecule_id': r.molecule_id, 'row': r.Index, 'issue': issue})
    return problems


# ---------------------------------------------------------------- legacy baselines
def legacy_baseline(queries, library_path, external_path=None, deterministic=False, **_):
    records, popularity = baseline.load_candidates(library_path, _targets(queries))
    return _from_strings(baseline.predict(queries, records, popularity, deterministic))


def legacy_consensus(queries, library_path, external_path=None, **_):
    records, popularity = baseline.load_candidates(library_path, _targets(queries))
    return _from_strings(consensus.predict_consensus(queries, records, popularity))


def legacy_improved(queries, library_path, external_path=None, mode='enhanced', deterministic=False, **_):
    records = improved.scan_library(library_path, _targets(queries))
    ranked = improved.predict(queries, records, mode, deterministic)
    # improved.py returns (library inchikey14, smiles); score by the SMILES like the other paths
    return {mid: [(smiles_key(s), s, None) for _, s in rows] for mid, rows in ranked.items()}


def legacy_hybrid(queries, library_path, external_path=None, deterministic=False, **_):
    records, _ = baseline.load_candidates(library_path, _targets(queries))
    coconut = pd.read_parquet(external_path, columns=['canonical_smiles', 'exact_mass', 'inchikey'])
    return _from_strings(hybrid.predict(queries, records, coconut, deterministic))


# ---------------------------------------------------------------- parameterised retrieval
RETRIEVAL_DEFAULTS = {
    'ppm': 35.0, 'min_delta': 0.006, 'max_peaks': 100, 'bin_width': 0.1, 'min_intensity': 0.01,
    'intensity_power': 0.5, 'mz_power': 0.5, 'consensus_alpha': 0.65, 'topk': 3,
    'max_precursor_error_ppm': 30.0, 'adducts': 'baseline',
    'tie_break': 'key',  # as consensus.py; 'none' keeps library order among exact ties
    # False reproduces baseline.load_candidates, whose 35 ppm pre-filter has no 0.006 Da
    # floor, so the floor applied later in predict() is ineffective below ~171 Da.
    'prefilter_floor': True,
    'max_mz': 1250.0, 'min_mz': 40.0,
}


def vectorize(mzs, intensities, p):
    if mzs is None or intensities is None:
        return {}
    mzs = np.asarray(mzs, dtype=np.float64).ravel()
    ints = np.asarray(intensities, dtype=np.float64).ravel()
    if mzs.shape != ints.shape:
        return {}
    valid = np.isfinite(mzs) & np.isfinite(ints) & (ints >= p['min_intensity'])
    valid &= (mzs >= p['min_mz']) & (mzs < p['max_mz'])
    mzs, ints = mzs[valid], ints[valid]
    if len(mzs) > p['max_peaks']:
        top = np.argpartition(ints, -p['max_peaks'])[-p['max_peaks']:]
        mzs, ints = mzs[top], ints[top]
    bins = np.rint(mzs / p['bin_width']).astype(np.int64)
    ip, mp = p['intensity_power'], p['mz_power']
    # np.sqrt for the default keeps bit-level parity with baseline.vectorize
    weights = (np.sqrt(ints) if ip == .5 else ints ** ip) * (np.sqrt(mzs / 100) if mp == .5 else (mzs / 100) ** mp)
    by_bin = defaultdict(float)
    for b, w in zip(bins, weights):
        by_bin[int(b)] = max(by_bin[int(b)], float(w))
    norm = math.sqrt(sum(w * w for w in by_bin.values()))
    return {b: w / norm for b, w in by_bin.items()} if norm else {}


def _matrix(vectors, dims):
    rows, cols, vals = [], [], []
    for r, vector in enumerate(vectors):
        for c, v in vector.items():
            rows.append(r)
            cols.append(c)
            vals.append(v)
    return sparse.csr_matrix((np.float32(vals), (rows, cols)), shape=(len(vectors), dims), dtype=np.float32)


class Retrieval:
    def __init__(self, library_path, queries, params=None):
        self.p = {**RETRIEVAL_DEFAULTS, **(params or {})}
        self.dims = int(math.ceil(self.p['max_mz'] / self.p['bin_width'])) + 2
        targets = np.sort(_targets(queries, self.p['adducts']))
        keys, smiles, masses, vectors = [], [], [], []
        cache = {}
        columns = ['molecular_formula', 'normalized_smiles', 'inchikey14', 'ms2_mzs',
                   'ms2_normalized_intensities', 'precursor_error_ppm']
        for batch in pq.ParquetFile(library_path).iter_batches(batch_size=8192, columns=columns):
            formulas = batch.column(0).to_pylist()
            for f in set(formulas):
                if f not in cache:
                    cache[f] = formula_mass(f)
            m = np.asarray([cache[f] for f in formulas], dtype=float)
            if not len(targets):
                break
            pos = np.searchsorted(targets, m)
            dist = np.minimum(abs(m - targets[np.maximum(pos - 1, 0)]), abs(m - targets[np.minimum(pos, len(targets) - 1)]))
            floor = self.p['min_delta'] if self.p['prefilter_floor'] else 0.0
            keep = np.flatnonzero(np.isfinite(m) & (dist <= np.maximum(m * self.p['ppm'] * 1e-6, floor)))
            if not len(keep):
                continue
            sel = batch.take(keep)
            for f, smi, key, mz, it, err in zip(*[sel.column(i).to_pylist() for i in range(6)]):
                if not smi or not key or not mz or not it:
                    continue
                if err is not None and abs(err) > self.p['max_precursor_error_ppm']:
                    continue
                vec = vectorize(mz, it, self.p)
                if vec:
                    keys.append(str(key))
                    smiles.append(str(smi))
                    masses.append(cache[f])
                    vectors.append(vec)
        self.keys, self.smiles = keys, smiles
        self.masses = np.asarray(masses)
        self.order = np.argsort(self.masses, kind='stable')
        self.sorted = self.masses[self.order]
        self.matrix = _matrix(vectors, self.dims)

    def candidates(self, center):
        if center is None or not len(self.sorted):
            return np.array([], dtype=int)
        delta = max(center * self.p['ppm'] * 1e-6, self.p['min_delta'])
        return self.order[np.searchsorted(self.sorted, center - delta):
                          np.searchsorted(self.sorted, center + delta, side='right')]

    def rank(self, group):
        center = center_info(group, self.p['adducts'], self.p['ppm'], self.p['min_delta'])['center']
        idx = self.candidates(center)  # unparseable adducts -> no candidates, never mass 0
        if not len(idx):
            return []
        vecs = [vectorize(r.ms2_mzs, r.ms2_normalized_intensities, self.p) for r in group.itertuples()]
        sims = (_matrix(vecs, self.dims) @ self.matrix[idx].T).toarray()
        cols = defaultdict(list)
        for c, i in enumerate(idx):
            cols[self.keys[i]].append(c)
        a, k = self.p['consensus_alpha'], self.p['topk']
        out = []
        for key, cs in cols.items():
            per_query = sims[:, cs].max(axis=1)
            score = a * float(per_query.max()) + (1 - a) * float(np.mean(np.sort(per_query)[-k:]))
            best = cs[int(np.argmax(sims[:, cs].max(axis=0)))]
            out.append((key, self.smiles[idx[best]], score))
        if self.p['tie_break'] == 'key':
            out.sort(key=lambda x: (-x[2], x[0]))
        else:  # legacy: stable sort keeps library order among exact ties
            out.sort(key=lambda x: -x[2])
        return out[:25]


def retrieval(queries, library_path, external_path=None, **params):
    model = Retrieval(library_path, queries, params)
    return {mid: model.rank(group) for mid, group in queries.groupby('molecule_id', sort=False)}


def neural_recipe(queries, library_path, external_path=None, **params):
    from casmi_exp.neural import neural_recipe as run_recipe  # torch only when needed
    return run_recipe(queries, library_path, external_path, **params)


METHODS = {'neural_recipe': neural_recipe, 'legacy_baseline': legacy_baseline, 'legacy_consensus': legacy_consensus,
           'legacy_improved': legacy_improved, 'legacy_hybrid': legacy_hybrid, 'retrieval': retrieval}


def run(name, queries, library_path, external_path=None, params=None):
    """Returns predictions; use ``run_with_info`` to also get method provenance."""
    return run_with_info(name, queries, library_path, external_path, params)[0]


def run_with_info(name, queries, library_path, external_path=None, params=None):
    if name not in METHODS:
        raise ValueError(f'Unknown method {name}; choose from {sorted(METHODS)}')
    result = METHODS[name](queries, library_path, external_path, **(params or {}))
    predictions, info = result if isinstance(result, tuple) else (result, {})
    if name.startswith('legacy_'):
        # Legacy scripts silently use neutral mass 0 when no adduct is recognised.
        unparsed = [mid for mid, g in queries.groupby('molecule_id', sort=False)
                    if center_info(g)['center'] is None]
        info = {**info, 'legacy_zero_center_molecules': unparsed}
    return predictions, info
