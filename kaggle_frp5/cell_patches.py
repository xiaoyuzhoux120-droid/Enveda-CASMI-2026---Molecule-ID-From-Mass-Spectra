"""Opt-in source patches for FRP5 cells 21 and 22 (layer review F2-F4). Each patch adds a switch read through
globals().get(NAME, False): with the switch absent or False the patched cell behaves exactly as the original
(tests/test_frp5_cell_patches.py runs both on the same stub inputs and compares output bytes).

F2  PXM_F2_FILTER          cell 22, after all fills: drop entries whose metric identity is empty (SMILES that do
                           not parse) or repeats an earlier entry's identity. Nothing is added and the order of the
                           rest is kept. In the original such entries reach submission.csv, where cell 38 rejects
                           them in a competition rerun (unless P5's cut at 25 happens to drop them).
F4  PXM_F4_FIRST_FINITE_NM cell 22, LOTUS index: the molecule's neutral mass is taken from its first spectrum with a
                           finite mass instead of its first spectrum. Changes only molecules whose first spectrum has no
                           neutral mass (adduct unknown to the frozen table).
F3  MASS_WATER_ADDUCTS     cell 21: the mass-prior adduct table also knows [M-H2O+H]+, [M+H-H2O]+, [M-2H2O+H]+ and
                           [M-H2O-H]-. Not used by any variant: it moves rank-1 leaders and has no calibration yet
                           (kaggle_frp5/adduct_mass_calibration.py measures whether the ppm band fits these adducts).
"""

H2O = 18.010564684
PROTON = 1.007276
WATER_ADDUCTS = {'[M-H2O+H]+': PROTON - H2O, '[M+H-H2O]+': PROTON - H2O, '[M-2H2O+H]+': PROTON - 2 * H2O,
                 '[M-H2O-H]-': -PROTON - H2O}


def _replace_once(src, old, new, what):
    n = src.count(old)
    if n != 1:
        raise ValueError(f'{what}: expected the original text once, found {n}')
    return src.replace(old, new)


def patch_cell22(src):
    src = _replace_once(src, """    reclaimed_smiles = []
    dedup_swaps = 0
""", """    reclaimed_smiles = []
    dedup_swaps = 0
    f2_on = bool(globals().get('PXM_F2_FILTER', False))
    f2_duplicates = f2_unparseable = f2_rows = 0
""", 'F2 counters')
    src = _replace_once(src, """        reclaimed_smiles.append(';'.join(res[:25]))
""", """        if f2_on:
            _kept, _seen2 = [], set()
            for s in res[:25]:
                k = _to_k14(s)
                if not k:
                    f2_unparseable += 1
                    continue
                if k in _seen2:
                    f2_duplicates += 1
                    continue
                _seen2.add(k)
                _kept.append(s)
            if _kept and len(_kept) < len(res[:25]):
                f2_rows += 1
                res = _kept
        reclaimed_smiles.append(';'.join(res[:25]))
""", 'F2 filter')
    src = _replace_once(src, """    rep['dedup_swaps'] = dedup_swaps
""", """    rep['dedup_swaps'] = dedup_swaps
    if f2_on:
        rep.update(f2_rows=f2_rows, f2_removed_duplicates=f2_duplicates, f2_removed_unparseable=f2_unparseable)
""", 'F2 report')
    src = _replace_once(src, """            _spec_df = pd.read_parquet(_spec_p, columns=['molecule_id', 'nm']).drop_duplicates('molecule_id')
""", """            _spec_df = pd.read_parquet(_spec_p, columns=['molecule_id', 'nm'])
            if globals().get('PXM_F4_FIRST_FINITE_NM', False):
                _first_any = set(_spec_df.drop_duplicates('molecule_id').loc[lambda d: pd.notna(d['nm']), 'molecule_id'].astype(str))
                _spec_df = _spec_df[pd.notna(pd.to_numeric(_spec_df['nm'], errors='coerce'))]
                rep['f4_molecules_recovered'] = int(len(set(_spec_df['molecule_id'].astype(str)) - _first_any))
            _spec_df = _spec_df.drop_duplicates('molecule_id')
""", 'F4 first finite nm')
    return src


def patch_cell21(src):
    return _replace_once(src, """                '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}
""", f"""                '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}}
        if globals().get('MASS_WATER_ADDUCTS', False):
            _ADD.update({WATER_ADDUCTS!r})
""", 'F3 water-loss adducts')
