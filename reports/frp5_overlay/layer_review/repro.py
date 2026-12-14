import math, numpy as np, pandas as pd, sys
import os; sys.path.insert(0, os.environ.get('CASMI_REPO', '.'))
import baseline
print('== R1 cell21 mass-prior adduct table vs competition adduct vocabulary (baseline.ADDUCT_MASS)')
_ADD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
        '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}
for a, d in baseline.ADDUCT_MASS.items():
    print(f'  {a:15s} cell21={_ADD.get(a)!s:12s} repo={d:.6f}', 'MISSING->no mass prior' if a not in _ADD else '')
# glucose [M+H-H2O]+ : precursor 163.06010 -> nm should be 180.06339
eq = pd.DataFrame(dict(molecule_id=['g', 'g'], precursor_mz=[163.060097, 181.070664], adduct=['[M-H2O+H]+', '[M+H]+']))
eq['nm'] = pd.to_numeric(eq.precursor_mz) - eq.adduct.map(_ADD)
print(eq)

print('== R3/R4 cell26 network')
ns = {'_NNET_NOTEBOOK': False}
exec(open('cell26.py').read(), ns)
lists = {'q': ['A', 'B', 'C', 'D', 'E']}
scores = {'q': np.array([0.0, 0.0, 0.0, 0.0, 1.0])}
base = ns['rerank_lists'](lists, scores, 0.35)
print('  input', lists['q'], '-> plain N-1c (lam .35)', base['q'])
scores2 = {'q': np.array([0.0, 1.0, 0.0, 0.0, 0.0])}
base2 = ns['rerank_lists'](lists, scores2, 0.35)
print('  evidence on rank 2 only ->', base2['q'], '(rank 1 changed vs input:', base2['q'][0] != 'A', ')')
arm = {'q': ['C', 'B', 'A', 'D', 'E']}
print('  lock_rank1(base2, arm) ->', ns['lock_rank1'](base2, arm)['q'], ' leader = N-1c leader, not the input leader A')
# single-candidate evidence amplification by z-score
s3 = {'q': np.array([0.0, 0.0, 0.0, 0.0, 1e-6])}
print('  evidence 1e-6 on rank 5 ->', ns['rerank_lists'](lists, s3, 0.35)['q'])
lst25 = {'q': [f'c{i}' for i in range(25)]}
s4 = np.zeros(25); s4[24] = 1e-6
print('  25-list, 1e-6 evidence on rank 25 -> new position', ns['rerank_lists'](lst25, {'q': s4}, 0.35)['q'].index('c24') + 1)
good = dict(molecule_id='m1', adduct='[M+H]+', precursor_mz=300.0, ms2_mzs=np.array([100.0, 150.0]),
            ms2_normalized_intensities=np.array([1.0, 0.5]))
bad = dict(molecule_id='m2', adduct='[M+H]+', precursor_mz=310.0, ms2_mzs=np.array([100.0, 150.0]),
           ms2_normalized_intensities=np.array([1.0, np.nan]))
try:
    ns['build_spectra'](pd.DataFrame([good, bad]), {'m1', 'm2'})
    print('  build_spectra ok')
except Exception as e:
    print('  build_spectra with ONE bad row in m2 raises', repr(e), '-> whole layer fails closed for every molecule')
na = dict(good, molecule_id='m3', adduct='[M+Na]+')
print('  spectra built for [M+Na]+-only molecule:', 'm3' in ns['build_spectra'](pd.DataFrame([good, na]), {'m1', 'm3'}))

print('== R6 cell22 LOTUS index: first row per molecule')
sp = pd.DataFrame(dict(molecule_id=['m', 'm'], nm=[np.nan, 180.0634]))
d = sp.drop_duplicates('molecule_id'); print('  nm used:', d.nm.tolist(), '-> molecule skipped (pd.notna false)')

print('== R2 cell22 step-3 fallback (lines 254-261) copied verbatim')
def k14(s): return {'OCC': 'LFQSCWFLJHTTHZ', 'CCO': 'LFQSCWFLJHTTHZ'}.get(s, s.upper())
res = ['CCO', 'CCN']
prim_list, c_s, v_s = ['CCO', 'CCN'], 'CCO;CCN;OCC', 'OCC'
for extra in (prim_list, c_s.split(';'), v_s.split(';')):
    for s in extra:
        if s and s not in res:
            res.append(s)
            if len(res) >= 25: break
    if len(res) >= 25: break
print('  result', res, 'identities', [k14(s) for s in res])

print('== R7 analog layer adduct table')
src = open('analog_layer.py').read().split('def formula_mass')[0]
ns2 = {}; exec(src.replace('from numba import njit, prange', ''), ns2)
for a in baseline.ADDUCT_MASS:
    print(f'  {a:15s}', 'used' if a in ns2['ADDUCT'] else 'SKIPPED (no analogs)')
