"""External-library rank-1 overlay for the FRP5 (0.495) notebook, with switchable fixes.

Drop-in replacement for FRP5 code cell 27 ("0.500 APEX OVERLAY"). With PRESET = 'baseline' the output
file is byte-identical to the original cell (tests/test_frp5_overlay.py runs both on the same inputs).
The other presets change only what the original does at rank 1:

  mass_guard  a reference may only be promoted if the monoisotopic mass of its structure (RDKit, from the
              SMILES that would be written) agrees with the query spectrum's neutral mass from its adduct
              (20 ppm + 0.005 Da; structure mass after neutralisation and largest-fragment selection). The
              original matches on precursor m/z and polarity only, so a [M+H]+ reference can be promoted for
              an [M+Na]+ query 21.98 Da away. The guard blocks a promotion that would have scored only if
              (a) the query's adduct label is wrong, (b) its precursor error exceeds the tolerance, or (c) the
              metric counts a structure as the answer although its neutral largest fragment has another mass.
              It is therefore no worse than the original only under those conditions (see
              adduct_mass_calibration.py and overlay_calibration.py, which measure them on train). If the
              query adduct or the reference SMILES cannot be parsed, the guard does not apply.
  dedupe      'string' (original): the promoted SMILES is removed from the list only if the same string is
              there. 'metric': every entry with the same metric identity (stereo removed, RDKit tautomer
              canonical, InChIKey first block; the identity cell 38 asserts unique) is removed. It differs from
              the original only where the original leaves two entries of one identity in the list; no later
              layer removes duplicates, so in a competition rerun cell 38 then stops the notebook (no score).
  require_parseable  references whose SMILES do not parse are skipped (the original would write them at rank 1,
              which cell 38 also rejects).
  metric      'cosine_sqrt' (original: sqrt intensities, 0.015 Da, greedy one-to-one) or 'entropy'
              (weighted spectral entropy, Li et al. 2021: relative floor 0.002, top 256 peaks, 0.01 Da,
              greedy one-to-one) - the setting calibrated on train.parquet in research/spectral_matching
              (branch claude/project-thread-me8ldr, results/overlay_calibration.json).

Every failure leaves submission.csv byte-for-byte as it was. Writes apex_extlib_audit.json and
apex_extlib_promotions.csv (one row per promotion) so two runs can be compared molecule by molecule.
"""
import json
import math
import os
import re
import shutil
import time

import numpy as np
import pandas as pd

PRESETS = {
    'baseline': dict(metric='cosine_sqrt', tau=0.80, frag_tol=0.015, k_peaks=4, lib_tau=0.90,
                     mass_guard=False, dedupe='string'),
    'guarded': dict(metric='cosine_sqrt', tau=0.80, frag_tol=0.015, k_peaks=4, lib_tau=0.90,
                    mass_guard=True, dedupe='metric', require_parseable=True),
    'entropy070': dict(metric='entropy', tau=0.70, frag_tol=0.01, k_peaks=4, lib_tau=0.90,
                       mass_guard=True, dedupe='metric', require_parseable=True),
    'entropy065': dict(metric='entropy', tau=0.65, frag_tol=0.01, k_peaks=4, lib_tau=0.90,
                       mass_guard=True, dedupe='metric', require_parseable=True),
}
MASS_PPM, MASS_DA = 20.0, 0.005
ELECTRON = 0.00054857990
ATOM = dict(H=1.00782503207, C=12.0, N=14.0030740048, O=15.9949146196, Na=22.9897692809, K=38.96370668,
            Cl=34.96885268, Br=78.9183371, S=31.97207100, P=30.97376163, F=18.99840322, Li=7.016004)
NAMED = {'ACN': 'C2H3N', 'FA': 'CH2O2', 'HCOOH': 'CH2O2', 'HCOO': 'CHO2', 'AC': 'C2H4O2', 'HAC': 'C2H4O2',
         'CH3COO': 'C2H3O2', 'MEOH': 'CH4O', 'TFA': 'C2HF3O2', 'NH4': 'NH4'}
LN4 = math.log(4.0)


# ---------------------------------------------------------------- masses and adducts
def formula_mass(formula):
    if not formula or not re.fullmatch(r'(?:[A-Z][a-z]?\d*)+', formula):
        return None
    total = 0.0
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', formula):
        if el not in ATOM:
            return None
        total += ATOM[el] * int(n or 1)
    return total


def adduct_neutral_mass(precursor, adduct):
    """Neutral monoisotopic mass from precursor m/z and an adduct like [M+H]+, [M-H2O+H]+, [2M+Na]+, [M+2H]2+,
    [M+HCOO]-, [M]+. Returns None when the adduct is not fully understood."""
    try:
        precursor = float(precursor)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(precursor) or precursor <= 0 or not isinstance(adduct, str):
        return None
    m = re.fullmatch(r'\[(\d*)M((?:[+-][0-9A-Za-z]+)*)\](\d*)([+-])', adduct.strip())
    if not m:
        return None
    mult = int(m.group(1) or 1)
    charge = int(m.group(3) or 1)
    sign = 1 if m.group(4) == '+' else -1
    delta = 0.0
    for op, token in re.findall(r'([+-])([0-9A-Za-z]+)', m.group(2)):
        k = re.fullmatch(r'(\d*)([A-Za-z][0-9A-Za-z]*)', token)
        if not k:
            return None
        count, name = int(k.group(1) or 1), k.group(2)
        mass = formula_mass(NAMED.get(name.upper(), name))
        if mass is None:
            return None
        delta += (1 if op == '+' else -1) * count * mass
    neutral = (precursor * charge + sign * charge * ELECTRON - delta) / mult
    return neutral if neutral > 0 else None


def _rdkit():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    return Chem, Descriptors, rdMolStandardize


class Structures:
    """Cached structure mass and metric identity (same rule as FRP5 cell 38's _rel_identity)."""

    def __init__(self):
        self.chem, self.desc, std = _rdkit()
        self.taut = std.TautomerEnumerator()
        self.uncharger, self.largest = std.Uncharger(), std.LargestFragmentChooser()
        self.mass, self.ident = {}, {}

    def exact_mass(self, smi):
        """Monoisotopic mass of the largest fragment after neutralisation, so that a protonated or salt form of a
        structure (same metric identity, e.g. C[NH+](C)C vs CN(C)C) gets the neutral structure's mass. Permanent
        charges (quaternary N) stay; RDKit then subtracts the electron mass, which the tolerance absorbs."""
        if smi not in self.mass:
            v = None
            try:
                mol = self.chem.MolFromSmiles(smi)
                if mol is not None:
                    v = float(self.desc.ExactMolWt(self.uncharger.uncharge(self.largest.choose(mol))))
            except Exception:
                v = None
            self.mass[smi] = v
        return self.mass[smi]

    def identity(self, smi):
        if smi not in self.ident:
            v = None
            try:
                mol = self.chem.MolFromSmiles(smi)
                if mol is not None:
                    self.chem.RemoveStereochemistry(mol)
                    v = self.chem.MolToInchiKey(self.taut.Canonicalize(mol))[:14] or None
            except Exception:
                v = None
            self.ident[smi] = v
        return self.ident[smi]


def mass_agrees(query_neutral, structure_mass):
    if query_neutral is None or structure_mass is None:
        return True                      # cannot judge: behave as the original overlay
    return abs(query_neutral - structure_mass) <= query_neutral * MASS_PPM * 1e-6 + MASS_DA


# ---------------------------------------------------------------- similarities
def calc_cosine(qm, qi, rm, ri, tol=0.015):
    """Original cell 27 kernel, unchanged."""
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = np.sqrt(qi), np.sqrt(ri)
    qa = qa / (np.linalg.norm(qa) + 1e-12)
    ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - tol, 'left')
    j1 = np.searchsorted(rm, qm + tol, 'right')
    pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j)
        s += p; n += 1
    return float(s), n


def entropy_prep(mz, it, floor=0.002, topk=256):
    """Weighted-entropy preprocessing as research/spectral_matching/smlib.preprocess(metric=1, ent_weight=True)."""
    mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return mz, it
    o = np.argsort(mz, kind='stable'); mz, it = mz[o], it[o]
    k = it >= floor * it.max(); mz, it = mz[k], it[k]
    if topk and len(mz) > topk:
        k = np.sort(np.argsort(-it, kind='stable')[:topk]); mz, it = mz[k], it[k]
    it = it / it.sum()
    s = -float(np.sum(it * np.log(it)))
    if s < 3.0:
        it = it ** (0.25 + 0.25 * s); it = it / it.sum()
    return mz, it


def calc_entropy(qm, qi, rm, ri, tol=0.01):
    """Greedy one-to-one weighted entropy similarity of two preprocessed spectra -> (similarity, matched peaks)."""
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    j0 = np.searchsorted(rm, qm - tol, 'left')
    j1 = np.searchsorted(rm, qm + tol, 'right')
    pairs = []
    for i in range(len(qm)):
        a = qi[i]
        for j in range(j0[i], j1[i]):
            b = ri[j]; s = a + b
            pairs.append(((s * math.log(s) - a * math.log(a) - b * math.log(b)) / LN4, i, j))
    if not pairs:
        return 0.0, 0
    pairs.sort(key=lambda p: (-p[0], p[1], p[2]))
    ui, uj, tot, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); tot += p; n += 1
    return float(tot), n


# ---------------------------------------------------------------- loading (as the original cell)
def load_queries(te):
    queries = {}
    for r in te.itertuples(index=False):
        mid = str(r.molecule_id)
        m = np.asarray(r.ms2_mzs, dtype=np.float64)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        prec = float(r.precursor_mz)
        mode = 1 if 'pos' in str(getattr(r, 'ionization_mode', 'positive')).lower() else -1
        adduct = str(getattr(r, 'adduct', ''))
        ok = (m > 0) & (it > 0) & (m <= prec + 0.5)
        m, it = m[ok], it[ok]
        o = np.argsort(m)
        m, it = m[o], it[o]
        queries.setdefault(mid, []).append(dict(mz=m, it=it, prec=prec, mode=mode, adduct=adduct,
                                                neutral=adduct_neutral_mass(prec, adduct)))
    return queries


def load_refs(inp, log=print):
    import glob
    refs = []
    meta_hits = sorted(glob.glob(inp + '/**/ext_meta.parquet', recursive=True), key=len)
    mz_hits = sorted(glob.glob(inp + '/**/ext_mz.npy', recursive=True), key=len)
    in_hits = sorted(glob.glob(inp + '/**/ext_in.npy', recursive=True), key=len)
    mass_hits = sorted(glob.glob(inp + '/**/ext_mass.parquet', recursive=True), key=len)
    if meta_hits and mz_hits and in_hits:
        try:
            log(f'[apex-extlib] Loading Takumu Hata extlib from {meta_hits[0]}...')
            meta_df = pd.read_parquet(meta_hits[0])
            mz_all = np.load(mz_hits[0], mmap_mode='r')
            in_all = np.load(in_hits[0], mmap_mode='r')
            mass_df = pd.read_parquet(mass_hits[0]) if mass_hits else None
            if mass_df is not None and 'exact_mass' in mass_df.columns:
                meta_df['exact_mass'] = mass_df['exact_mass'].values
                meta_df = meta_df[meta_df['exact_mass'].notna() & (meta_df['exact_mass'] > 0)].copy()
            for idx, row in meta_df.iterrows():
                try:
                    mode = 1 if 'pos' in str(row.get('ionization_mode', 'pos')).lower() else -1
                    prec = float(row['precursor_mz'])
                    nm = float(row.get('exact_mass', prec - (1.007276 * mode)))
                    smi = str(row['normalized_smiles'])
                    key = str(row.get('inchikey14', ''))
                    mz_p = np.asarray(mz_all[idx], dtype=np.float64)
                    it_p = np.asarray(in_all[idx], dtype=np.float64)
                    mask = (mz_p > 0) & (it_p > 0)
                    mz_p, it_p = mz_p[mask], it_p[mask]
                    if len(mz_p) < 3:
                        continue
                    o = np.argsort(mz_p)
                    refs.append((mode, prec, mz_p[o], it_p[o], key, smi, nm))
                except Exception:
                    continue
            log(f'[apex-extlib] Loaded {len(refs)} reference spectra from Source A.')
        except Exception as e:
            log(f'[apex-extlib] Source A loading error: {e}')
    mb_hits = sorted(glob.glob(inp + '/**/spectra.parquet', recursive=True),
                     key=lambda p: ('massbank' not in p.lower(), len(p)))
    if mb_hits and 'massbank' in mb_hits[0].lower():
        try:
            log(f'[apex-extlib] Loading MassBank harmonized from {mb_hits[0]}...')
            mb_df = pd.read_parquet(mb_hits[0], columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities',
                                                         'is_casmi_subset'])
            mb_df = mb_df[(~mb_df.is_casmi_subset.astype(bool)) & mb_df.smiles.notna()]
            for row in mb_df.itertuples(index=False):
                try:
                    mode = 1 if 'pos' in str(row.ion_mode).lower() else -1
                    nm = float(row.exact_mass)
                    prec = nm + (1.007276 * mode)
                    smi = str(row.smiles)
                    mz_p = np.asarray(row.mzs, dtype=np.float64)
                    it_p = np.asarray(row.intensities, dtype=np.float64)
                    mask = (mz_p > 0) & (it_p > 0)
                    mz_p, it_p = mz_p[mask], it_p[mask]
                    if len(mz_p) < 3:
                        continue
                    o = np.argsort(mz_p)
                    refs.append((mode, prec, mz_p[o], it_p[o], '', smi, nm))
                except Exception:
                    continue
            log(f'[apex-extlib] Total references after Source B: {len(refs)} spectra.')
        except Exception as e:
            log(f'[apex-extlib] Source B loading error: {e}')
    return refs


# ---------------------------------------------------------------- the overlay
def promote(smis, match_smi, dedupe, structures):
    """New list with match_smi at rank 1. Returns (new list, previous 1-based rank of the match or 0)."""
    if dedupe == 'metric' and structures is not None:
        key = structures.identity(match_smi)
        if key is not None:
            same = [k for k, s in enumerate(smis) if s == match_smi or structures.identity(s) == key]
            rest = [s for k, s in enumerate(smis) if k not in set(same)]
            return ([match_smi] + rest)[:25], (same[0] + 1 if same else 0)
    if match_smi in smis:
        return [match_smi] + [s for s in smis if s != match_smi], smis.index(match_smi) + 1
    return ([match_smi] + smis)[:25], 0


def sort_refs(refs):
    order = np.argsort([r[1] for r in refs], kind='stable')
    sorted_refs = [refs[i] for i in order]
    return sorted_refs, np.array([r[1] for r in sorted_refs])


def best_match(q_list, sorted_refs, prec_array, cfg, structures=None, cache=None, key=None, counters=None,
               exclude=None):
    """Best reference over all query spectra of one molecule -> (score, matched peaks, smiles, sorted ref index).
    exclude: optional predicate on a reference tuple (calibration: drop the truth's own spectra)."""
    cache = {} if cache is None else cache
    best = (0.0, 0, None, -1)
    for qn, q in enumerate(q_list):
        tol = q['prec'] * 10e-6 + 0.002
        lo = np.searchsorted(prec_array, q['prec'] - tol, 'left')
        hi = np.searchsorted(prec_array, q['prec'] + tol, 'right')
        for ri in range(lo, hi):
            ref = sorted_refs[ri]
            if ref[0] != q['mode']:
                continue
            if exclude is not None and exclude(ref):
                continue
            if cfg.get('require_parseable') and structures.identity(ref[5]) is None:
                if counters is not None:
                    counters['unparseable'] = counters.get('unparseable', 0) + 1
                continue
            if cfg['mass_guard'] and not mass_agrees(q['neutral'], structures.exact_mass(ref[5])):
                if counters is not None:
                    counters['guarded'] = counters.get('guarded', 0) + 1
                continue
            if cfg['metric'] == 'cosine_sqrt':
                score, n_matched = calc_cosine(q['mz'], q['it'], ref[2], ref[3], cfg['frag_tol'])
            else:
                qk = ('q', key, qn)
                if qk not in cache:
                    cache[qk] = entropy_prep(q['mz'], q['it'])
                if ('r', ri) not in cache:
                    cache[('r', ri)] = entropy_prep(ref[2], ref[3])
                score, n_matched = calc_entropy(*cache[qk], *cache[('r', ri)], cfg['frag_tol'])
            if n_matched >= cfg['k_peaks'] and score > best[0]:
                best = (score, n_matched, ref[5], ri)
    return best


def rerank(sub, queries, refs, lib_max, cfg, structures=None):
    """Pure function: returns (new smiles strings, audit dict, promotion rows)."""
    sorted_refs, prec_array = sort_refs(refs)
    cache, counters = {}, {}
    hits = promoted = 0
    out, rows = [], []
    for mid, smiles_str in zip(sub['molecule_id'].astype(str), sub['smiles'].astype(str)):
        smis = [s for s in smiles_str.split(';') if s]
        new_smis = list(smis)
        try:
            if lib_max.get(mid, 0.0) >= cfg['lib_tau']:
                out.append(smiles_str)
                continue
            q_list = queries.get(mid, [])
            if not q_list:
                out.append(smiles_str)
                continue
            best_score, best_k, match_smi, _ = best_match(q_list, sorted_refs, prec_array, cfg, structures, cache,
                                                          mid, counters)
            if match_smi is not None and best_score >= cfg['tau']:
                hits += 1
                new_smis, before = promote(smis, match_smi, cfg['dedupe'], structures)
                changed_top = before != 1
                promoted += int(changed_top)
                rows.append(dict(molecule_id=mid, score=round(best_score, 5), matched_peaks=best_k,
                                 smiles=match_smi, previous_rank=before, top1_changed=changed_top))
        except Exception:
            new_smis = smis
        out.append(';'.join(new_smis) if new_smis else smiles_str)
    audit = dict(hits=hits, promoted=promoted, mass_guard_skipped_pairs=counters.get('guarded', 0),
                 unparseable_skipped_pairs=counters.get('unparseable', 0))
    return out, audit, rows


def run(work='/kaggle/working', inp='/kaggle/input', preset='baseline', log=print, **overrides):
    t0 = time.monotonic()
    cfg = dict(PRESETS[preset], **overrides)
    sub_path = os.path.join(work, 'submission.csv')
    if not os.path.exists(sub_path):
        log('[apex-extlib] submission.csv not found; overlay skipped')
        return None
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    shutil.copy(sub_path, os.path.join(work, 'submission_pre_apex_extlib.csv'))
    import glob
    test_paths = sorted(glob.glob(inp + '/**/test.parquet', recursive=True),
                        key=lambda p: ('mass-spectra' not in p.lower(), len(p)))
    if not test_paths:
        log('[apex-extlib] test.parquet not found; overlay skipped')
        return None
    queries = load_queries(pd.read_parquet(test_paths[0]))
    lib_max = {}
    ev_path = os.path.join(work, 'frozen_candidate_evidence.parquet')
    if os.path.exists(ev_path):
        try:
            ev = pd.read_parquet(ev_path, columns=['molecule_id', 'library_max'])
            lib_max = {str(m): float(v) for m, v in ev.groupby('molecule_id', sort=False).library_max.first().items()}
        except Exception:
            pass
    refs = load_refs(inp, log)
    if not refs:
        log('[apex-extlib] No external reference spectra available; keeping submission untouched.')
        return None
    needs_rdkit = cfg['mass_guard'] or cfg['dedupe'] == 'metric' or cfg.get('require_parseable')
    structures = Structures() if needs_rdkit else None
    new_smiles, audit, rows = rerank(sub, queries, refs, lib_max, cfg, structures)
    res_df = sub.copy()
    res_df['smiles'] = new_smiles
    assert len(res_df) == len(sub)
    assert res_df['smiles'].str.split(';').map(len).max() <= 25
    if cfg['dedupe'] == 'metric':
        for text in res_df.smiles:
            keys = [structures.identity(s) for s in text.split(';')]
            known = [k for k in keys if k is not None]
            assert len(known) == len(set(known)), 'overlay produced a duplicate metric identity'
    tmp_path = os.path.join(work, 'submission.tmp.csv')
    res_df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, sub_path)
    elapsed = round(time.monotonic() - t0, 1)
    if preset == 'baseline' and not overrides:
        report = dict(molecules=len(sub), hits=audit['hits'], promoted=audit['promoted'], elapsed_s=elapsed)
    else:
        report = dict(molecules=len(sub), elapsed_s=elapsed, preset=preset, config=cfg, **audit)
        pd.DataFrame(rows, columns=['molecule_id', 'score', 'matched_peaks', 'smiles', 'previous_rank',
                                    'top1_changed']).to_csv(os.path.join(work, 'apex_extlib_promotions.csv'),
                                                            index=False)
    with open(os.path.join(work, 'apex_extlib_audit.json'), 'w') as f:
        json.dump(report, f, indent=2)
    log(f'[apex-extlib] SUCCESS: {audit["hits"]} library matches (TAU={cfg["tau"]}, K={cfg["k_peaks"]}), '
        f'{audit["promoted"]} Rank-1 promotions applied in {elapsed}s.')
    return report
