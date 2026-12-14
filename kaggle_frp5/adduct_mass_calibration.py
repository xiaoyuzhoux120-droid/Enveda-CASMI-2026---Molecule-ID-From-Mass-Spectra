"""Per-adduct mass accuracy of the competition's own labels (manual Kaggle run on train.parquet; read-only).

For timsTOF spectra (ingest_lib == 'enveda-180', the hidden test's instrument) it compares the neutral mass derived
from (precursor_mz, adduct label) with the monoisotopic mass of the labelled molecular formula:

    ppm = (label_neutral_mass - formula_mass) / formula_mass * 1e6

and reports, per adduct, the quantiles of ppm and two rates that decide open questions of the FRP5 work:

  outside_guard  |error| > 20 ppm + 0.005 Da. The overlay mass guard (kaggle_frp5/overlay_v2.py) can only cost score
                 on such spectra (wrong label or large precursor error); this rate bounds how often.
  outside_free   |ppm - MASS_CENTER| > MASS_FREE (-1.5, 3 ppm): cell 21's mass prior would penalise the TRUE
                 structure. For the water-loss adducts (layer review F3) this says whether the band measured on
                 [M+H]+ etc. also fits them; if not, enabling MASS_WATER_ADDUCTS would push correct answers down.

No model, no candidates, no leakage path: it only uses each spectrum's own label and formula.

    python adduct_mass_calibration.py --train /kaggle/input/<competition>/train.parquet --out /kaggle/working/adduct_mass
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import overlay_v2 as ov  # noqa: E402

ATOMS = dict(H=1.00782503207, C=12.0, N=14.0030740048, O=15.9949146196, P=30.97376163, S=31.97207100,
             F=18.99840322, Cl=34.96885268, Br=78.9183371, I=126.904473, Na=22.9897692809, K=38.96370668,
             Si=27.9769265325, B=11.0093054, Se=79.9165213, As=74.9215965)
MASS_CENTER, MASS_FREE = -1.5, 3.0
CELL21_TABLE = {'[M+H]+', '[M-H]-', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+CH2O2-H]-', '[M+Cl]-'}


def formula_mass(formula):
    if not isinstance(formula, str):
        return np.nan
    f = formula.strip().rstrip('+-')
    if not f or not re.fullmatch(r'(?:[A-Z][a-z]?\d*)+', f):
        return np.nan
    total = 0.0
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        if el not in ATOMS:
            return np.nan
        total += ATOMS[el] * int(n or 1)
    return total


def summarise(frame):
    rows = []
    for adduct, g in frame.groupby('adduct', sort=True):
        ppm = g.ppm.to_numpy()
        ok = np.isfinite(ppm)
        p = ppm[ok]
        q = np.quantile(p, [0.01, 0.05, 0.5, 0.95, 0.99]) if len(p) else [np.nan] * 5
        rows.append(dict(adduct=adduct, spectra=int(len(g)), structures=int(g.inchikey14.nunique()),
                         parsed=int(ok.sum()), in_cell21_table=adduct in CELL21_TABLE,
                         ppm_q01=q[0], ppm_q05=q[1], ppm_median=q[2], ppm_q95=q[3], ppm_q99=q[4],
                         outside_guard=float(np.mean(~g.guard_ok[ok])) if ok.any() else np.nan,
                         outside_free=float(np.mean(np.abs(p - MASS_CENTER) > MASS_FREE)) if ok.any() else np.nan))
    return pd.DataFrame(rows).sort_values('spectra', ascending=False)


def run(train, out='adduct_mass', instrument_lib='enveda-180', log=print):
    t0 = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ['ingest_lib', 'inchikey14', 'adduct', 'precursor_mz', 'molecular_formula']
    meta = pq.read_table(train, columns=cols).to_pandas()
    meta = meta[meta.ingest_lib == instrument_lib].reset_index(drop=True)
    mass = meta.molecular_formula.map(formula_mass).to_numpy(float)
    label = np.array([np.nan if v is None else v for v in
                      (ov.adduct_neutral_mass(p, a) for p, a in zip(meta.precursor_mz, meta.adduct))], float)
    meta['ppm'] = (label - mass) / mass * 1e6
    meta['guard_ok'] = np.abs(label - mass) <= label * ov.MASS_PPM * 1e-6 + ov.MASS_DA
    table = summarise(meta)
    table.to_csv(out / 'adduct_mass_table.csv', index=False)
    unparsed = meta[~np.isfinite(label)].adduct.value_counts().head(20).to_dict()
    summary = dict(spectra=len(meta), instrument_lib=instrument_lib,
                   unparsed_adduct_spectra=int((~np.isfinite(label)).sum()), unparsed_top=unparsed,
                   overall_outside_guard=float(np.mean(~meta.guard_ok[np.isfinite(meta.ppm)])),
                   seconds=round(time.monotonic() - t0, 1), note='label vs formula only; not a leaderboard estimate')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=float))
    log(table.to_string(index=False))
    log(json.dumps(summary, default=float))
    return summary, table


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--train', required=True)
    ap.add_argument('--out', default='adduct_mass')
    ap.add_argument('--instrument-lib', default='enveda-180')
    a = ap.parse_args()
    run(a.train, a.out, a.instrument_lib)
