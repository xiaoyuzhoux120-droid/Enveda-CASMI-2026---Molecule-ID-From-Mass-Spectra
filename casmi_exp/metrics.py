"""MRR@K per molecule, with explicit handling of duplicates, invalid SMILES and K overflow."""
import numpy as np
import pandas as pd


def per_molecule(predictions, truth, k=25):
    """``truth`` has molecule_id and inchikey14. Missing predictions score 0.

    Rank = 1-based position of the first entry whose 2D key equals the truth key
    within the first ``k`` entries *as submitted*: duplicates and invalid SMILES
    occupy positions, as they would in a submitted list.
    """
    rows = []
    for record in truth.itertuples():
        ranked = predictions.get(record.molecule_id, [])
        keys = [r[0] for r in ranked]
        top = keys[:k]
        rank = top.index(record.inchikey14) + 1 if record.inchikey14 in top else 0
        valid = [x for x in top if x is not None]
        scores = [r[2] for r in ranked if r[2] is not None]
        rows.append({'molecule_id': record.molecule_id, 'truth_key': record.inchikey14,
                     'rank': rank, 'reciprocal_rank': 1 / rank if rank else 0.0,
                     'top1': int(rank == 1), 'top5': int(0 < rank <= 5), 'top10': int(0 < rank <= 10),
                     f'top{k}': int(rank > 0), 'n_predicted': len(keys), 'over_k': int(len(keys) > k),
                     'invalid_smiles': len(top) - len(valid), 'duplicate_keys': len(valid) - len(set(valid)),
                     'top_score': scores[0] if scores else np.nan,
                     'margin': scores[0] - scores[1] if len(scores) > 1 else np.nan,
                     'tied_at_top': int(len(scores) > 1 and scores[0] == scores[1])})
    return pd.DataFrame(rows)


def bootstrap_ci(values, repetitions=1000, seed=42):
    values = np.asarray(values, dtype=float)
    if not len(values) or repetitions <= 0:
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (repetitions, len(values)))].mean(1)
    return np.quantile(means, [.025, .975]).tolist()


def summarize(frame, k=25, repetitions=1000, seed=42):
    if frame.empty:
        raise ValueError('Cannot summarise an empty evaluation')
    ci = bootstrap_ci(frame.reciprocal_rank, repetitions, seed)
    out = {'molecules': int(len(frame)), 'mrr': float(frame.reciprocal_rank.mean()),
           'mrr_ci95': ci, 'top1': float(frame.top1.mean()), 'top5': float(frame.top5.mean()),
           'top10': float(frame.top10.mean()), f'top{k}': float(frame[f'top{k}'].mean()),
           'lists_over_k': int(frame.over_k.sum()), 'invalid_smiles': int(frame.invalid_smiles.sum()),
           'duplicate_keys': int(frame.duplicate_keys.sum()), 'tied_at_top': int(frame.tied_at_top.sum())}
    if 'truth_in_window' in frame:
        covered = frame[frame.truth_in_window == 1]
        out['truth_in_library_window'] = float(frame.truth_in_window.mean())
        out['conditional_mrr'] = float(covered.reciprocal_rank.mean()) if len(covered) else None
    return out


def paired_difference(a, b, repetitions=2000, seed=42):
    """Bootstrap CI of mean(a - b) over molecules shared by both per-molecule frames."""
    joined = a.set_index('molecule_id')[['reciprocal_rank']].join(
        b.set_index('molecule_id')[['reciprocal_rank']], lsuffix='_a', rsuffix='_b', how='inner')
    diff = (joined.reciprocal_rank_a - joined.reciprocal_rank_b).to_numpy()
    return {'molecules': int(len(diff)), 'difference': float(diff.mean()) if len(diff) else None,
            'ci95': bootstrap_ci(diff, repetitions, seed)}
