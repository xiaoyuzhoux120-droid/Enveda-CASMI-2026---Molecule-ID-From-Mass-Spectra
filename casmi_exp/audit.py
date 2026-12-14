"""Data audits that need the real competition file (runnable on synthetic data too)."""
import numpy as np
import pyarrow.parquet as pq

from casmi_exp.methods import smiles_key


def audit_keys(train_path, sample=20000, seed=42):
    """Local scoring compares 2D keys. Check that the supplied ``inchikey14`` equals
    the RDKit InChIKey block of ``normalized_smiles``; mismatches mean SMILES-based
    and key-based scoring disagree for those structures."""
    table = pq.read_table(train_path, columns=['inchikey14', 'normalized_smiles']).to_pandas().drop_duplicates()
    if len(table) > sample:
        table = table.sample(sample, random_state=seed)
    computed = table.normalized_smiles.map(smiles_key)
    invalid = computed.isna()
    mismatch = ~invalid & (computed != table.inchikey14)
    keys_per_smiles = table.groupby('normalized_smiles').inchikey14.nunique()
    smiles_per_key = table.groupby('inchikey14').normalized_smiles.nunique()
    return {'pairs_checked': int(len(table)), 'unparseable_smiles': int(invalid.sum()),
            'key_mismatch': int(mismatch.sum()), 'key_mismatch_rate': float(mismatch.mean()),
            'smiles_with_multiple_keys': int((keys_per_smiles > 1).sum()),
            'keys_with_multiple_smiles': int((smiles_per_key > 1).sum()),
            'examples': table[mismatch].head(5).assign(computed=computed[mismatch].head(5)).to_dict('records')}


def audit_copies(train_path, query_source='enveda-np-examples'):
    """Count byte-identical spectra (same m/z and intensity arrays) across rows/sources.

    A copy of a validation query that stays in the reference library lets the query
    match itself, inflating known-spectrum validation (improved.py --validation,
    casmi_ml.known_audit). Run this on the real train.parquet to size the effect.
    """
    from collections import defaultdict

    from casmi_exp.data import signature
    seen = defaultdict(set)   # signature -> sources
    keys = defaultdict(set)   # signature -> inchikey14 values
    rows = 0
    for batch in pq.ParquetFile(train_path).iter_batches(
            batch_size=8192, columns=['inchikey14', 'ingest_lib', 'ms2_mzs', 'ms2_normalized_intensities']):
        frame = batch.to_pandas()
        for key, source, mz, it in zip(frame.inchikey14, frame.ingest_lib, frame.ms2_mzs,
                                       frame.ms2_normalized_intensities):
            sig = signature(mz, it)
            seen[sig].add(source)
            keys[sig].add(key)
            rows += 1
    query_sigs = [s for s, sources in seen.items() if query_source in sources]
    return {'rows': rows, 'distinct_spectra': len(seen),
            'duplicate_rows': rows - len(seen),
            'signatures_in_multiple_sources': sum(len(v) > 1 for v in seen.values()),
            'signatures_with_conflicting_keys': sum(len(v) > 1 for v in keys.values()),
            f'{query_source}_spectra': len(query_sigs),
            f'{query_source}_copied_in_other_sources': sum(len(seen[s]) > 1 for s in query_sigs)}
