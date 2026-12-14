"""Self-contained offline data audit for CASMI 2026 (no predictions, no network).

Dependencies: Python 3.10+, numpy, pandas, pyarrow; RDKit optional (structure-key
checks are reported as skipped without it). This file is embedded verbatim in
kaggle_audit/casmi_offline_audit.ipynb, so it must not import casmi_exp or the
repository scripts. Its mass tables are tested for parity with baseline.py and
casmi_exp.methods.

Checks: input presence, schema, file hashes, malformed rows, duplicate spectra
(cross-source copies, NP-query copies, conflicting labels, test==train copies),
known/unknown indicators for test molecules, adduct vocabulary, structure-key
consistency, and sort-determinism fingerprints for the mass orders the legacy
scripts depend on. It never ranks candidates and never writes a submission.
"""
import contextlib
import hashlib
import io
import json
import math
import os
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

AUDIT_VERSION = 1
ATOMIC_MASS = {
    "H": 1.00782503223, "C": 12.0, "N": 14.00307400443, "O": 15.99491461957, "P": 30.97376199842,
    "S": 31.9720711744, "F": 18.99840316273, "Cl": 34.968852682, "Br": 78.9183376, "I": 126.904468,
    "Si": 27.97692653465, "B": 11.00930536, "Na": 22.9897692820, "K": 38.9637064864,
}
PROTON = 1.007276466621
WATER = 18.01056468403
ELECTRON = 0.000548579909
LEGACY_ADDUCT_MASS = {  # identical to baseline.ADDUCT_MASS (parity-tested)
    "[M+H]+": PROTON, "[M+NH4]+": 18.033825553, "[M-H2O+H]+": PROTON - WATER,
    "[M-2H2O+H]+": PROTON - 2 * WATER, "[M+Na]+": 22.989218, "[M+K]+": 38.963158, "[M-H]-": -PROTON,
    "[M-H2O-H]-": -WATER - PROTON, "[M+CH2O2-H]-": 46.005479303 - PROTON, "[M+Cl]-": 34.969402,
}
SPECIAL = {'H': 1.00782503223, 'NH4': 18.03437413, 'HCOO': 44.99765396, 'CH3COO': 59.01330402,
           'ACN': 41.02654910, 'FA': 46.00547930, 'Hac': 60.02113406, 'HAc': 60.02113406}
FORMULA_PATTERN = re.compile(r"([A-Z][a-z]?)(\d*)")
ADDUCT_RE = re.compile(r'^\[(\d*)M((?:[+-][A-Za-z0-9]+)*)\](\d*)([+-])$')

SCHEMA = {
    'train': {'inchikey14': 'string', 'normalized_smiles': 'string', 'molecular_formula': 'string',
              'ingest_lib': 'string', 'ms2_mzs': 'list', 'ms2_normalized_intensities': 'list',
              'precursor_mz': 'number', 'adduct': 'string', 'precursor_error_ppm': 'number',
              'ionization_mode': 'string', 'instrument_type': 'string', 'collision_energy_ev': 'any'},
    'test': {'molecule_id': 'any', 'ms2_mzs': 'list', 'ms2_normalized_intensities': 'list',
             'precursor_mz': 'number', 'adduct': 'string'},
    'external': {'canonical_smiles': 'string', 'exact_mass': 'number', 'inchikey': 'string'},
}
SOURCES = {
    'train': 'kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -f train.parquet -p data',
    'test': 'kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -f test.parquet -p data',
    'external': 'kaggle datasets download -d aidensong123/casmi26-coconut-202609 -f coconut_structures.parquet -p external',
}


class MissingInputs(FileNotFoundError):
    pass


def formula_mass(formula):
    if not isinstance(formula, str) or not formula:
        return math.nan
    pos, mass = 0, 0.0
    for match in FORMULA_PATTERN.finditer(formula):
        if match.start() != pos or match.group(1) not in ATOMIC_MASS:
            return math.nan
        mass += ATOMIC_MASS[match.group(1)] * int(match.group(2) or 1)
        pos = match.end()
    return mass if pos == len(formula) else math.nan


def parse_adduct(text):
    """Same rules as casmi_exp.methods.parse_adduct; None when not reliably parseable."""
    match = ADDUCT_RE.match(text.strip()) if isinstance(text, str) else None
    if not match:
        return None
    multiplier, charge = int(match.group(1) or 1), int(match.group(3) or 1)
    if multiplier < 1 or charge < 1:
        return None
    sign = 1 if match.group(4) == '+' else -1
    total, consumed = 0.0, ''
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


def signature(mzs, intensities):
    """Byte identity of a spectrum; identical to casmi_exp.data.signature."""
    return hashlib.sha256(np.asarray(mzs, dtype=np.float64).tobytes() +
                          np.asarray(intensities, dtype=np.float64).tobytes()).digest()


# ------------------------------------------------------------------ inputs
def locate_inputs(data_dir=None, external=None, search_kaggle=True):
    """Resolve train/test/external parquet files or raise MissingInputs listing
    every missing file, where it was looked for and how to obtain it."""
    wanted = {'train': 'train.parquet', 'test': 'test.parquet', 'external': 'coconut_structures.parquet'}
    found, missing = {}, []
    for role, name in wanted.items():
        candidates = []
        if role == 'external' and external:
            candidates.append(Path(external))
        elif data_dir:
            candidates.append(Path(data_dir) / name)
        hit = next((p for p in candidates if p.is_file()), None)
        if hit is None and search_kaggle and Path('/kaggle/input').exists():
            matches = sorted(Path('/kaggle/input').rglob(name))
            if len(matches) == 1:
                hit = matches[0]
            elif len(matches) > 1:
                missing.append(f'{role}: {len(matches)} copies of {name} under /kaggle/input: '
                               f'{[str(m) for m in matches]}; attach only one')
                continue
            candidates.append(Path('/kaggle/input') / '**' / name)
        if hit is None:
            missing.append(f'{role}: {name} not found (looked in {[str(c) for c in candidates]}); '
                           f'obtain with: {SOURCES[role]}')
        else:
            found[role] = hit
    if missing:
        raise MissingInputs('Missing audit inputs:\n  - ' + '\n  - '.join(missing))
    return found


def sha256_file(path, limit=None):
    h, read = hashlib.sha256(), 0
    with open(path, 'rb') as handle:
        while chunk := handle.read(1 << 22):
            h.update(chunk)
            read += len(chunk)
            if limit and read >= limit:
                break
    size = os.path.getsize(path)
    return {'path': str(path), 'bytes': size, 'sha256': h.hexdigest(), 'partial': bool(limit and read < size)}


# ------------------------------------------------------------------ schema
def _family(arrow_type):
    text = str(arrow_type)
    if text.startswith(('list', 'large_list', 'fixed_size_list')):
        return 'list'
    if text in ('string', 'large_string', 'utf8', 'large_utf8') or text.startswith('dictionary'):
        return 'string'
    if text.startswith(('double', 'float', 'int', 'uint', 'halffloat')):
        return 'number'
    return text


def schema_report(path, role):
    handle = pq.ParquetFile(path)
    schema = handle.schema_arrow
    present = {f.name: _family(f.type) for f in schema}
    spec = SCHEMA[role]
    missing = [c for c in spec if c not in present]
    mismatched = {c: {'expected': t, 'found': present[c]} for c, t in spec.items()
                  if c in present and t != 'any' and present[c] != t}
    return {'rows': handle.metadata.num_rows, 'row_groups': handle.metadata.num_row_groups,
            'columns': present, 'missing_required': missing, 'type_mismatches': mismatched,
            'ok': not missing and not mismatched}


# ------------------------------------------------------------------ row scan
def _valid_peak_count(mzs, intensities):
    mz = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(intensities, dtype=np.float64)
    keep = np.isfinite(mz) & np.isfinite(it) & (it >= .01) & (mz >= 40) & (mz < 1250)
    return int(keep.sum())


def scan(path, role, columns):
    """Stream rows once; collect quality counters and per-row arrays needed later."""
    handle = pq.ParquetFile(path)
    names = [c for c in columns if c in handle.schema_arrow.names]
    counters = Counter()
    rows = defaultdict(list)
    for batch in handle.iter_batches(batch_size=8192, columns=names):
        data = {c: batch.column(c).to_pylist() for c in names}
        for i in range(batch.num_rows):
            mz = data['ms2_mzs'][i] if 'ms2_mzs' in data else None
            it = data['ms2_normalized_intensities'][i] if 'ms2_normalized_intensities' in data else None
            precursor = data.get('precursor_mz', [None] * batch.num_rows)[i]
            counters['rows'] += 1
            if mz is None or it is None or not len(mz):
                counters['missing_peaks'] += 1
                sig, usable = None, 0
            elif len(mz) != len(it):
                counters['peak_length_mismatch'] += 1
                sig, usable = None, 0
            else:
                sig = signature(mz, it)
                usable = _valid_peak_count(mz, it)
                if not usable:
                    counters['no_usable_peaks_after_legacy_filter'] += 1
            if precursor is None or not np.isfinite(precursor):
                counters['missing_precursor'] += 1
            rows['signature'].append(sig)
            rows['usable_peaks'].append(usable)
            for c in names:
                if c not in ('ms2_mzs', 'ms2_normalized_intensities'):
                    rows[c].append(data[c][i])
    return dict(counters), pd.DataFrame(rows)


# ------------------------------------------------------------------ analyses
def duplicate_report(train, test, query_source='enveda-np-examples'):
    sources, keys = defaultdict(set), defaultdict(set)
    for sig, src, key in zip(train.signature, train.ingest_lib, train.inchikey14):
        if sig is not None:
            sources[sig].add(src)
            keys[sig].add(key)
    np_sigs = {s for s, v in sources.items() if query_source in v}
    np_rows = train[train.ingest_lib == query_source]
    copied_np_keys = {k for s, k in zip(np_rows.signature, np_rows.inchikey14) if s in np_sigs and len(sources[s]) > 1}
    pairs = Counter()
    for v in sources.values():
        if len(v) > 1:
            for a in sorted(v):
                for b in sorted(v):
                    if a < b:
                        pairs[f'{a} | {b}'] += 1
    test_sigs = [s for s in test.signature if s is not None]
    test_in_train = [s for s in test_sigs if s in sources]
    test_mol_hit = test[[s in sources for s in test.signature]].molecule_id.nunique() if len(test) else 0
    return {'train_rows_with_signature': int(train.signature.notna().sum()),
            'train_distinct_spectra': len(sources),
            'train_duplicate_rows': int(train.signature.notna().sum()) - len(sources),
            'signatures_in_multiple_sources': sum(len(v) > 1 for v in sources.values()),
            'signatures_with_conflicting_inchikey14': sum(len(v) > 1 for v in keys.values()),
            f'{query_source}_spectra': int(len(np_rows)),
            f'{query_source}_spectra_copied_in_other_sources': sum(len(sources[s]) > 1 for s in np_sigs),
            f'{query_source}_molecules_with_a_copied_spectrum': len(copied_np_keys),
            'top_source_pairs_sharing_spectra': dict(pairs.most_common(10)),
            'test_spectra': len(test_sigs), 'test_spectra_identical_to_a_train_spectrum': len(test_in_train),
            'test_molecules_with_an_identical_train_spectrum': int(test_mol_hit),
            'test_internal_duplicate_spectra': len(test_sigs) - len(set(test_sigs)),
            'note': 'Copies of validation queries left in the reference library inflate known-spectrum '
                    'validation; test==train copies are legitimate competition signal, reported for context.'}


def adduct_report(frame, name):
    counts = frame.adduct.fillna('<missing>').astype(str).value_counts()
    rows = []
    for adduct, n in counts.items():
        fn = parse_adduct(adduct) if adduct != '<missing>' else None
        rows.append({'adduct': adduct, 'spectra': int(n), 'legacy_supported': adduct in LEGACY_ADDUCT_MASS,
                     'parseable_extended': fn is not None})
    table = pd.DataFrame(rows)
    total = int(table.spectra.sum()) if len(table) else 0
    unsupported = table[~table.legacy_supported] if len(table) else table
    return table, {f'{name}_spectra': total, f'{name}_distinct_adducts': int(len(table)),
                   f'{name}_spectra_legacy_unsupported': int(unsupported.spectra.sum()) if len(table) else 0,
                   f'{name}_spectra_unparseable_even_extended':
                       int(table[~table.parseable_extended].spectra.sum()) if len(table) else 0}


def neutral(precursor, adduct, table):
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
        value = precursor - LEGACY_ADDUCT_MASS.get(adduct, math.nan) if isinstance(adduct, str) else math.nan
    return value if np.isfinite(value) and value > 0 else math.nan


def test_molecule_groups(test, train_masses, ppm=35.0, min_delta=.006):
    """Known/unknown indicators per test molecule (no labels needed)."""
    train_masses = np.sort(train_masses[np.isfinite(train_masses)])
    train_sig_set = set(test.attrs.get('train_signatures', ()))
    rows = []
    for mid, group in test.groupby('molecule_id', sort=False):
        out = {'molecule_id': mid, 'spectra': len(group)}
        for table in ('legacy', 'extended'):
            values = np.asarray([neutral(p, a, table) for p, a in zip(group.precursor_mz, group.adduct)])
            used = values[np.isfinite(values)]
            center = float(np.median(used)) if len(used) else None
            status = 'unparseable' if center is None else 'ok' if len(used) == len(values) else 'partial'
            out[f'center_status_{table}'] = status
            if table == 'legacy':
                out['center_mass'] = center
        center = out['center_mass']
        if center is None:
            out['train_structures_in_window'] = None
        else:
            delta = max(center * ppm * 1e-6, min_delta)
            out['train_structures_in_window'] = int(np.searchsorted(train_masses, center + delta, side='right')
                                                    - np.searchsorted(train_masses, center - delta))
        out['identical_train_spectrum'] = any(s in train_sig_set for s in group.signature if s is not None)
        rows.append(out)
    frame = pd.DataFrame(rows)

    def label(r):
        if r.identical_train_spectrum:
            return 'exact_spectrum_in_train'
        if r.center_status_legacy == 'unparseable':
            return 'no_center_legacy_adducts'
        return 'mass_candidates_in_train' if r.train_structures_in_window else 'no_train_structure_in_window'
    frame['group'] = [label(r) for r in frame.itertuples()] if len(frame) else []
    return frame


def train_molecule_groups(train, query_source='enveda-np-examples'):
    per_key = train.groupby('inchikey14').agg(spectra=('ingest_lib', 'size'),
                                              sources=('ingest_lib', lambda s: len(set(s))))
    np_keys = set(train.loc[train.ingest_lib == query_source, 'inchikey14'])
    other = train[train.ingest_lib != query_source]
    np_sigs = set(train.loc[train.ingest_lib == query_source, 'signature'])
    other_nocopy = other[~other.signature.isin(np_sigs)]
    known_any = np_keys & set(other.inchikey14)
    known_nocopy = np_keys & set(other_nocopy.inchikey14)
    return {'train_molecules': int(len(per_key)),
            'molecules_with_1_spectrum': int((per_key.spectra == 1).sum()),
            'molecules_with_2plus_spectra (known-protocol eligible)': int((per_key.spectra >= 2).sum()),
            f'{query_source}_molecules': len(np_keys),
            f'{query_source}_known_via_other_sources': len(known_any),
            f'{query_source}_known_after_removing_identical_copies': len(known_nocopy),
            f'{query_source}_only_unknown_proxy': len(np_keys - known_any)}


def structure_key_report(train, external, sample=20000, seed=42):
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
    except ImportError:
        return {'status': 'skipped: rdkit not importable in this environment'}

    def key(smiles):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
        return Chem.MolToInchiKey(mol)[:14] if mol is not None and mol.GetNumAtoms() else None

    out = {'status': 'ok', 'rdkit': __import__('rdkit').__version__}
    pairs = train[['inchikey14', 'normalized_smiles']].drop_duplicates()
    out['train_pairs'] = int(len(pairs))
    out['train_smiles_with_multiple_keys'] = int((pairs.groupby('normalized_smiles').inchikey14.nunique() > 1).sum())
    out['train_keys_with_multiple_smiles'] = int((pairs.groupby('inchikey14').normalized_smiles.nunique() > 1).sum())
    out['train_bad_key_format'] = int((~pairs.inchikey14.astype(str).str.fullmatch(r'[A-Z]{14}')).sum())
    for name, frame, key_col, smiles_col in [('train', pairs, 'inchikey14', 'normalized_smiles'),
                                             ('external', external, 'inchikey', 'canonical_smiles')]:
        if frame is None or not len(frame):
            continue
        part = frame.sample(min(sample, len(frame)), random_state=seed)
        computed = part[smiles_col].map(key)
        given = part[key_col].astype(str).str[:14]
        bad = computed.isna()
        mismatch = ~bad & (computed != given)
        out[f'{name}_checked'] = int(len(part))
        out[f'{name}_unparseable_smiles'] = int(bad.sum())
        out[f'{name}_key_mismatch'] = int(mismatch.sum())
        out[f'{name}_mismatch_examples'] = part[mismatch].head(5)[[key_col, smiles_col]].assign(
            computed=computed[mismatch].head(5)).to_dict('records')
    out['note'] = ('Local scoring compares the first InChIKey block of predicted SMILES with the label; '
                   'mismatches mean key-based and SMILES-based scoring disagree.')
    return out


def _perm_digest(perm):
    return hashlib.sha256(np.ascontiguousarray(perm, dtype=np.int64).tobytes()).hexdigest()


def order_fingerprint(masses, name):
    masses = np.asarray(masses, dtype=np.float64)
    default, stable = np.argsort(masses), np.argsort(masses, kind='stable')
    _, counts = np.unique(masses[np.isfinite(masses)], return_counts=True)
    return {'array': name, 'length': int(len(masses)),
            'tied_values': int((counts > 1).sum()), 'rows_in_ties': int(counts[counts > 1].sum()),
            'default_argsort_sha256': _perm_digest(default), 'stable_argsort_sha256': _perm_digest(stable),
            'positions_default_vs_stable_differ': int((default != stable).sum()),
            'input_sha256': hashlib.sha256(masses.tobytes()).hexdigest()}


def legacy_record_masses(train, test_neutral, tolerance_ppm=35):
    """Masses of exactly the records baseline.load_candidates retains, in file order."""
    targets = np.sort(np.asarray(test_neutral, dtype=np.float64))
    masses = train.molecular_formula.map(formula_mass).to_numpy(dtype=np.float64)
    if not len(targets):
        return masses[:0]
    pos = np.searchsorted(targets, masses)
    left = targets[np.maximum(pos - 1, 0)]
    right = targets[np.minimum(pos, len(targets) - 1)]
    distance = np.minimum(abs(masses - left), abs(masses - right))
    keep = np.isfinite(masses) & (distance <= masses * tolerance_ppm * 1e-6)
    ppm = pd.to_numeric(train.precursor_error_ppm, errors='coerce').to_numpy()
    keep &= ~(np.isfinite(ppm) & (np.abs(ppm) > 30))
    keep &= (train.inchikey14.fillna('').astype(str) != '').to_numpy() & (train.normalized_smiles.fillna('').astype(str) != '').to_numpy()
    keep &= np.asarray(train.usable_peaks) > 0
    return masses[keep]


def runtime_info():
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            np.show_runtime()
    except Exception as error:  # older numpy
        buffer.write(f'np.show_runtime unavailable: {error}')
    return {'python': sys.version.split()[0], 'platform': platform.platform(), 'machine': platform.machine(),
            'processor': platform.processor(), 'numpy': np.__version__, 'pandas': pd.__version__,
            'pyarrow': pq.__name__ and __import__('pyarrow').__version__,
            'numpy_runtime': buffer.getvalue()[:4000], 'cpu_count': os.cpu_count()}


# ------------------------------------------------------------------ driver
def run(data_dir=None, external=None, out='casmi_offline_audit', hash_limit=None, key_sample=20000,
        search_kaggle=True):
    started = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = locate_inputs(data_dir, external, search_kaggle)
    report = {'audit_version': AUDIT_VERSION, 'started_unix': started, 'inputs': {k: str(v) for k, v in files.items()},
              'environment': runtime_info(), 'synthetic_marker': None}
    marker = Path(files['train']).parent / 'SYNTHETIC.json'
    if marker.exists():
        report['synthetic_marker'] = json.loads(marker.read_text())
    report['file_hashes'] = {k: sha256_file(v, hash_limit) for k, v in files.items()}
    report['schema'] = {role: schema_report(path, role) for role, path in files.items()}
    broken = {r: s for r, s in report['schema'].items() if not s['ok']}
    if broken:
        (out / 'audit.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
        raise ValueError(f'Schema problems (see {out / "audit.json"}): {json.dumps(broken, default=str)[:2000]}')
    train_counters, train = scan(files['train'], 'train', list(SCHEMA['train']))
    test_counters, test = scan(files['test'], 'test', list(SCHEMA['test']))
    report['row_quality'] = {'train': train_counters, 'test': test_counters}
    external_frame = pd.read_parquet(files['external'], columns=list(SCHEMA['external']))
    report['duplicates'] = duplicate_report(train, test)
    train_adducts, train_summary = adduct_report(train, 'train')
    test_adducts, test_summary = adduct_report(test, 'test')
    train_adducts.to_csv(out / 'adducts_train.csv', index=False)
    test_adducts.to_csv(out / 'adducts_test.csv', index=False)
    report['adducts'] = {**train_summary, **test_summary}
    report['train_groups'] = train_molecule_groups(train)
    test.attrs['train_signatures'] = {s for s in train.signature if s is not None}
    train_struct_masses = (train.drop_duplicates('inchikey14').molecular_formula.map(formula_mass)
                           .to_numpy(dtype=np.float64))
    groups = test_molecule_groups(test, train_struct_masses)
    groups.to_csv(out / 'test_molecule_groups.csv', index=False)
    report['test_groups'] = groups.group.value_counts().to_dict() if len(groups) else {}
    report['test_center_status'] = {t: groups[f'center_status_{t}'].value_counts().to_dict()
                                    for t in ('legacy', 'extended')} if len(groups) else {}
    report['structure_keys'] = structure_key_report(train, external_frame, key_sample)
    test_neutral = np.asarray([neutral(p, a, 'legacy') for p, a in zip(test.precursor_mz, test.adduct)])
    report['sort_determinism'] = {
        'note': 'Compare *_sha256 between environments: different default_argsort_sha256 for the same '
                'input_sha256 means equal-mass ties are ordered differently, so legacy scripts can emit '
                'different rankings for exact score ties (deterministic=True removes this dependence).',
        'legacy_records': order_fingerprint(legacy_record_masses(train, test_neutral[np.isfinite(test_neutral)]),
                                            'baseline.load_candidates retained record masses'),
        'external': order_fingerprint(external_frame.exact_mass.to_numpy(dtype=np.float64),
                                      'hybrid coconut exact_mass'),
        'all_train_formula_masses': order_fingerprint(train.molecular_formula.map(formula_mass)
                                                      .to_numpy(dtype=np.float64), 'all train formula masses')}
    report['seconds'] = round(time.time() - started, 1)
    (out / 'audit.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
    (out / 'SUMMARY.md').write_text(summary_markdown(report))
    return report


def summary_markdown(report):
    d, a, s = report['duplicates'], report['adducts'], report['sort_determinism']
    lines = ['# CASMI offline audit summary', '',
             f"- synthetic marker: {'YES - synthetic data' if report['synthetic_marker'] else 'none (real data)'}",
             f"- rows: train {report['schema']['train']['rows']:,}, test {report['schema']['test']['rows']:,}",
             f"- malformed rows: train {report['row_quality']['train']}, test {report['row_quality']['test']}",
             f"- duplicate train spectra: {d['train_duplicate_rows']:,}; in >1 source: {d['signatures_in_multiple_sources']:,}; "
             f"conflicting labels: {d['signatures_with_conflicting_inchikey14']:,}",
             f"- NP spectra copied elsewhere: {d['enveda-np-examples_spectra_copied_in_other_sources']:,} of "
             f"{d['enveda-np-examples_spectra']:,} ({d['enveda-np-examples_molecules_with_a_copied_spectrum']:,} molecules)",
             f"- test molecules with an identical train spectrum: {d['test_molecules_with_an_identical_train_spectrum']:,}",
             f"- adduct spectra not in legacy table: train {a['train_spectra_legacy_unsupported']:,}, "
             f"test {a['test_spectra_legacy_unsupported']:,}; unparseable even with extended parser: "
             f"train {a['train_spectra_unparseable_even_extended']:,}, test {a['test_spectra_unparseable_even_extended']:,}",
             f"- test molecule groups: {report['test_groups']}",
             f"- test center status: {report['test_center_status']}",
             f"- train/NP groups: {report['train_groups']}",
             f"- structure keys: {json.dumps({k: v for k, v in report['structure_keys'].items() if not k.endswith('examples')}, default=str)}",
             f"- legacy record order: ties {s['legacy_records']['tied_values']:,}, default argsort "
             f"{s['legacy_records']['default_argsort_sha256'][:16]}, stable {s['legacy_records']['stable_argsort_sha256'][:16]}",
             f"- external order: default argsort {s['external']['default_argsort_sha256'][:16]}",
             f"- numpy {report['environment']['numpy']}, python {report['environment']['python']}, "
             f"{report['environment']['machine']}", f"- seconds: {report['seconds']}", '']
    return '\n'.join(lines)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--data-dir')
    parser.add_argument('--external')
    parser.add_argument('--out', default='casmi_offline_audit')
    parser.add_argument('--hash-limit', type=int, default=None)
    args = parser.parse_args()
    try:
        result = run(args.data_dir, args.external, args.out, args.hash_limit)
    except MissingInputs as error:
        print(error, file=sys.stderr)
        sys.exit(2)
    print(summary_markdown(result))
