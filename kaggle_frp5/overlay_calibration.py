"""Calibrate the FRP5 extlib rank-1 overlay on the REAL attached libraries (manual Kaggle run; read-only).

Queries are timsTOF spectra of train.parquet (ingest_lib == 'enveda-180', the hidden test's instrument) grouped
by structure, as the hidden test groups spectra by molecule. References are exactly what the overlay loads
(overlay_v2.load_refs: the GNPS extlib rebuild and MassBank harmonized). Three situations per molecule:

  as_is          the structure has reference spectra in the external library: a promotion is correct only if it
                 promotes that structure (metric identity), otherwise it is wrong;
  truth_removed  the same molecules with every reference of that structure removed (a structure the library
                 does not hold, but its relatives are there): any promotion is wrong;
  novel          molecules whose structure is not in the library at all: any promotion is wrong.

For each configuration (metric x mass guard, thresholds swept afterwards) it reports promotion rates, the time
per molecule and peak memory. It writes no submission and needs no internet:

    python overlay_calibration.py --train /kaggle/input/<competition>/train.parquet --input-root /kaggle/input \
        --molecules 600 --out /kaggle/working/overlay_calibration

Reading: the overlay only changes rank 1, so a config is better if it raises as_is correct promotions without
raising wrong / truth_removed / novel promotions. This is not a leaderboard estimate.
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import overlay_v2 as ov  # noqa: E402

SEARCHES = {'cosine': dict(ov.PRESETS['baseline']), 'cosine_guard': dict(ov.PRESETS['guarded']),
            'entropy': dict(ov.PRESETS['entropy070'], mass_guard=False),
            'entropy_guard': dict(ov.PRESETS['entropy070'])}
TAUS = {'cosine': [0.70, 0.75, 0.80, 0.85, 0.90], 'entropy': [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]}
CURRENT = ('cosine', 0.80)


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def load_queries(train, molecules, seed, ref_keys, per_molecule=6):
    cols = ['inchikey14', 'normalized_smiles', 'ingest_lib', 'adduct', 'precursor_mz', 'ionization_mode']
    meta = pq.read_table(train, columns=cols).to_pandas()
    meta['row'] = np.arange(len(meta))
    meta = meta[(meta.ingest_lib == 'enveda-180') & meta.precursor_mz.notna()]
    keys = meta.inchikey14.drop_duplicates()
    known = keys[keys.isin(ref_keys)].to_numpy()
    novel = keys[~keys.isin(ref_keys)].to_numpy()
    rng = np.random.default_rng(seed)
    pick_known = rng.permutation(known)[:molecules // 2]
    pick_novel = rng.permutation(novel)[:molecules - len(pick_known)]
    chosen = pd.concat([pd.DataFrame({'inchikey14': pick_known, 'group': 'known'}),
                        pd.DataFrame({'inchikey14': pick_novel, 'group': 'novel'})])
    rows = meta[meta.inchikey14.isin(chosen.inchikey14)]
    rows = rows.groupby('inchikey14', sort=True).head(per_molecule)
    want = set(rows.row.tolist())
    peaks, start = {}, 0
    for batch in pq.ParquetFile(train).iter_batches(batch_size=65536,
                                                     columns=['ms2_mzs', 'ms2_normalized_intensities']):
        n = batch.num_rows
        for i in range(start, start + n):
            if i in want:
                peaks[i] = (batch.column(0)[i - start].values.to_numpy(zero_copy_only=False),
                            batch.column(1)[i - start].values.to_numpy(zero_copy_only=False))
        start += n
    rows = rows.assign(ms2_mzs=[peaks[r][0] for r in rows.row],
                       ms2_normalized_intensities=[peaks[r][1] for r in rows.row],
                       molecule_id=rows.inchikey14)
    queries = ov.load_queries(rows)
    truth = rows.drop_duplicates('inchikey14').set_index('inchikey14').normalized_smiles.to_dict()
    return queries, truth, chosen.set_index('inchikey14').group.to_dict(), rows


def run(train, input_root, molecules=600, seed=20261214, out='overlay_calibration', log=print):
    t0 = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    refs = ov.load_refs(str(input_root), log)
    if not refs:
        raise SystemExit('no external reference spectra found under ' + str(input_root))
    sorted_refs, prec_array = ov.sort_refs(refs)
    ref_keys = set(r[4] for r in refs if r[4])
    t_refs = time.monotonic() - t0
    queries, truth, group, rows = load_queries(train, molecules, seed, ref_keys)
    t_queries = time.monotonic() - t0 - t_refs
    structures = ov.Structures()
    truth_id = {k: structures.identity(s) for k, s in truth.items()}

    def same_structure(ref, key):
        if ref[4]:
            return ref[4] == key
        return structures.identity(ref[5]) == truth_id.get(key)   # MassBank rows carry no key

    records, timing = [], {}
    for name, cfg in SEARCHES.items():
        cache, ts = {}, time.monotonic()
        for key, q_list in queries.items():
            situations = ['as_is', 'truth_removed'] if group[key] == 'known' else ['novel']
            for situation in situations:
                exclude = (lambda ref, k=key: same_structure(ref, k)) if situation == 'truth_removed' else None
                score, n, smi, _ = ov.best_match(q_list, sorted_refs, prec_array, cfg, structures, cache, key,
                                                 exclude=exclude)
                want = truth_id.get(key)
                correct = smi is not None and want is not None and structures.identity(smi) == want
                records.append(dict(search=name, inchikey14=key, situation=situation, score=score, peaks=n,
                                    promoted_smiles=smi, correct=bool(correct),
                                    adducts=';'.join(sorted({q['adduct'] for q in q_list}))))
        timing[name] = round(time.monotonic() - ts, 1)
    df = pd.DataFrame(records)
    df.to_csv(out / 'best_matches.csv', index=False)
    table = []
    for name in SEARCHES:
        metric = 'cosine' if name.startswith('cosine') else 'entropy'
        for tau in TAUS[metric]:
            d = df[df.search == name]
            prom = d.score >= tau
            row = dict(search=name, tau=tau)
            for situation in ['as_is', 'truth_removed', 'novel']:
                s = d.situation == situation
                row[f'{situation}_n'] = int(s.sum())
                if situation == 'as_is':
                    row['as_is_correct'] = float((prom & s & d.correct).sum() / max(s.sum(), 1))
                    row['as_is_wrong'] = float((prom & s & ~d.correct).sum() / max(s.sum(), 1))
                else:
                    row[f'{situation}_false'] = float((prom & s).sum() / max(s.sum(), 1))
            table.append(row)
    table = pd.DataFrame(table)
    table.to_csv(out / 'calibration_table.csv', index=False)
    current = table[(table.search == CURRENT[0]) & (table.tau == CURRENT[1])].iloc[0]
    dominating = table[(table.as_is_correct >= current.as_is_correct) & (table.as_is_wrong <= current.as_is_wrong)
                       & (table.truth_removed_false <= current.truth_removed_false)
                       & (table.novel_false <= current.novel_false)]
    summary = dict(molecules=len(queries), known=int(sum(v == 'known' for v in group.values())),
                   query_spectra=len(rows), references=len(refs), seed=seed,
                   seconds=dict(load_refs=round(t_refs, 1), load_queries=round(t_queries, 1), search=timing,
                                total=round(time.monotonic() - t0, 1)),
                   peak_rss_mb=round(peak_rss_mb(), 1), current=current.to_dict(),
                   configs_no_worse_on_all_four_rates=dominating.to_dict('records'),
                   note='Train-derived panel; not a leaderboard estimate.')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=float))
    log(table.to_string(index=False))
    log(json.dumps({k: summary[k] for k in ['molecules', 'known', 'references', 'seconds', 'peak_rss_mb']}))
    return summary, table


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--train', required=True)
    ap.add_argument('--input-root', required=True)
    ap.add_argument('--molecules', type=int, default=600)
    ap.add_argument('--seed', type=int, default=20261214)
    ap.add_argument('--out', default='overlay_calibration')
    a = ap.parse_args()
    run(a.train, a.input_root, a.molecules, a.seed, a.out)
