"""Query/library construction with explicit anti-leakage rules.

Query frames carry only test-shaped columns (no structure, formula or source);
labels live in a separate ``truth`` table that methods never receive.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from casmi_ml.data import split_key

QUERY_COLUMNS = ['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct',
                 'ionization_mode', 'instrument_type', 'collision_energy_ev', 'precursor_error_ppm']
LABEL_COLUMNS = ['inchikey14', 'normalized_smiles', 'molecular_formula', 'ingest_lib']


def signature(mzs, intensities):
    return hashlib.sha256(np.asarray(mzs, dtype=np.float64).tobytes() +
                          np.asarray(intensities, dtype=np.float64).tobytes()).digest()


def select_query_keys(train_path, protocol, seed):
    meta = pq.read_table(train_path, columns=['inchikey14', 'ingest_lib']).to_pandas()
    meta = meta[meta.inchikey14.map(lambda k: isinstance(k, str) and len(k) == 14)]
    if protocol.get('query_source'):
        meta = meta[meta.ingest_lib == protocol['query_source']]
        keys = sorted(set(meta.inchikey14))
    elif protocol['kind'] == 'known':
        # Without a separate query source, a "known" query needs at least one
        # other spectrum of the same molecule to stay in the library.
        counts = meta.inchikey14.value_counts()
        keys = sorted(counts.index[counts >= 2])
    else:
        keys = sorted(set(meta.inchikey14))
    if protocol['split'] != 'all':
        keys = [k for k in keys if split_key(k) == protocol['split']]
    rng = np.random.default_rng(seed)
    limit = protocol.get('max_query_molecules')
    if limit and len(keys) > limit:
        keys = sorted(rng.choice(keys, limit, replace=False).tolist())
    return keys


def _sample_per_molecule(frame, rng, count):
    keep = []
    for _, ids in sorted(frame.groupby('inchikey14').indices.items()):
        keep.extend(np.sort(ids[rng.permutation(len(ids))[:count(len(ids))]]).tolist())
    return frame.iloc[np.sort(keep)].reset_index(drop=True)


def build(train_path, protocol, seed, workdir):
    """Return (queries, truth, library_path, stats). Library is written as parquet."""
    if protocol['kind'] not in ('known', 'unknown'):
        raise ValueError(protocol['kind'])
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    keys = set(select_query_keys(train_path, protocol, seed))
    if not keys:
        raise ValueError('No query molecules selected')
    source = protocol.get('query_source')
    parquet = pq.ParquetFile(train_path)
    query_parts, pending = [], []
    library_path = workdir / 'library.parquet'
    writer = None
    stats = {'library_spectra': 0, 'removed_query_spectra': 0, 'removed_unknown_masking': 0,
             'removed_source': 0, 'removed_identical_copies': 0}
    # Pass 1: queries (needed before copies can be recognised).
    offset = 0
    for batch in parquet.iter_batches(batch_size=8192):
        frame = batch.to_pandas()
        frame['_row'] = np.arange(offset, offset + len(frame))
        offset += len(frame)
        is_query = frame.inchikey14.isin(keys)
        if source:
            is_query &= frame.ingest_lib == source
        if is_query.any():
            query_parts.append(frame[is_query])
    queries = pd.concat(query_parts, ignore_index=True)
    if protocol['kind'] == 'known' and not source:
        rng = np.random.default_rng(seed + 1)
        fraction = protocol.get('known_query_fraction', .5)
        queries = _sample_per_molecule(queries, rng, lambda n: min(n - 1, max(1, int(n * fraction))))
    if protocol.get('max_spectra_per_molecule'):
        rng = np.random.default_rng(seed)
        n = protocol['max_spectra_per_molecule']
        queries = _sample_per_molecule(queries, rng, lambda size: min(size, n))
    query_rows = np.unique(queries['_row'].to_numpy())
    query_sigs = {signature(r.ms2_mzs, r.ms2_normalized_intensities) for r in queries.itertuples()}
    # Pass 2: library = everything else, minus leakage paths.
    offset = 0
    for batch in parquet.iter_batches(batch_size=8192):
        frame = batch.to_pandas()
        rows = np.arange(offset, offset + len(frame))
        offset += len(frame)
        # Unsampled spectra of query molecules are not queries: in the known
        # protocol they remain legitimate references.
        is_query = pd.Series(np.isin(rows, query_rows), index=frame.index)
        drop = is_query.copy()
        stats['removed_query_spectra'] += int(is_query.sum())
        if protocol['kind'] == 'unknown':
            masked = frame.inchikey14.isin(keys) & ~drop
            stats['removed_unknown_masking'] += int(masked.sum())
            drop |= masked
        if protocol.get('exclude_source_from_library'):
            masked = (frame.ingest_lib == protocol['exclude_source_from_library']) & ~drop
            stats['removed_source'] += int(masked.sum())
            drop |= masked
        if protocol.get('exclude_identical_copies'):
            sigs = np.asarray([signature(m, i) in query_sigs for m, i in
                               zip(frame.ms2_mzs, frame.ms2_normalized_intensities)], dtype=bool)
            masked = sigs & ~drop.to_numpy()
            stats['removed_identical_copies'] += int(masked.sum())
            drop |= masked
        kept = frame[~drop]
        if len(kept):
            table = pa.Table.from_pandas(kept, schema=batch.schema, preserve_index=False)
            writer = writer or pq.ParquetWriter(library_path, batch.schema)
            writer.write_table(table)
            stats['library_spectra'] += len(kept)
    if writer:
        writer.close()
    queries = queries.reset_index(drop=True)
    truth = (queries[['inchikey14', 'normalized_smiles', 'ingest_lib']]
             .drop_duplicates('inchikey14').rename(columns={'ingest_lib': 'query_source'}))
    # Opaque ids: a method must not be able to read the answer from the id.
    ids = {k: 'q_' + hashlib.sha256(f'{seed}:{k}'.encode()).hexdigest()[:16] for k in truth.inchikey14}
    truth['molecule_id'] = truth.inchikey14.map(ids)
    queries['molecule_id'] = queries.inchikey14.map(ids)
    stats.update(query_molecules=len(truth), query_spectra=len(queries))
    return queries[QUERY_COLUMNS].copy(), truth.reset_index(drop=True), library_path, stats


def labelled_test(test_path, labels_path):
    test = pd.read_parquet(test_path)
    labels = pd.read_parquet(labels_path).rename(columns={'smiles': 'normalized_smiles'})
    missing = set(test.molecule_id) - set(labels.molecule_id)
    if missing:
        raise ValueError(f'{len(missing)} test molecules lack labels')
    cols = [c for c in QUERY_COLUMNS if c in test.columns]
    labels = labels.rename(columns={'class': 'query_source'})
    return test[cols].copy(), labels[['molecule_id', 'inchikey14', 'normalized_smiles', 'query_source']]
