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
