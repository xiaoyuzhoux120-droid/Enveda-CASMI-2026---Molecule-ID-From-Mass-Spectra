"""FRP5 extlib overlay: original cell 27 vs kaggle_frp5/overlay_v2 on a hand-made /kaggle tree.

Structures are real (caffeine, theobromine, glucose, ...) so RDKit masses and identities are meaningful;
spectra are tiny hand-written peak lists. Nothing here is competition data.
"""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from kaggle_frp5 import overlay_v2 as ov

REPO = Path(__file__).resolve().parents[1]
BASELINE_NB = REPO / 'kaggle_frp5' / 'baseline' / 'casmi26-nightly-frp5-20261119.ipynb'

CAFFEINE_A = 'Cn1c(=O)c2c(ncn2C)n(C)c1=O'           # extlib spelling
CAFFEINE_B = 'CN1C=NC2=C1C(=O)N(C(=O)N2C)C'          # pipeline spelling, same metric identity
THEOBROMINE = 'Cn1cnc2c1c(=O)[nH]c(=O)n2C'
GLUCOSE = 'OCC1OC(O)C(O)C(O)C1O'
QUERCETIN = 'O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12'
CAFFEINE_MASS = 194.080376
PROTON = 1.007276467
PEAKS = [138.0662, 110.0713, 83.0604, 69.0447, 56.0495, 42.0338]
INTENS = [1.0, 0.45, 0.3, 0.2, 0.15, 0.1]


def original_cell27():
    nb = json.loads(BASELINE_NB.read_text())
    src = ''.join(nb['cells'][27]['source'])
    assert src.startswith('# ===== 0.500 APEX OVERLAY')
    body = src[:src.rindex('\ntry:\n    _apex_extlib_overlay()')]
    scope = {}
    exec(compile(body, 'frp5_cell27', 'exec'), scope)
    return scope['_apex_extlib_overlay']


def write_tree(root):
    inp, work = root / 'input', root / 'working'
    (inp / 'enveda-mass-spectra').mkdir(parents=True)
    (inp / 'extlib').mkdir()
    work.mkdir()
    h = CAFFEINE_MASS + PROTON
    na = CAFFEINE_MASS + 22.989218
    test = pd.DataFrame({
        'molecule_id': ['m1', 'm2', 'm3', 'm4'],
        'ms2_mzs': [PEAKS, PEAKS, PEAKS, [300.1, 250.2, 200.3, 150.4]],
        'ms2_normalized_intensities': [INTENS] * 3 + [[1.0, .5, .4, .3]],
        'precursor_mz': [h, na, h, 330.0],
        'ionization_mode': ['positive'] * 4,
        'adduct': ['[M+H]+', '[M+Na]+', '[M+H]+', '[M+H]+'],
    })
    test.to_parquet(inp / 'enveda-mass-spectra' / 'test.parquet', index=False)
    # ref 0: caffeine [M+H]+ (correct). ref 1: same peaks at the [M+Na]+ m/z of caffeine but the structure is
    # glucose (mass 180.06, cannot be the answer of a 194.08 query). ref 2: unrelated peaks at m4's precursor.
    meta = pd.DataFrame({'ionization_mode': ['positive'] * 3, 'precursor_mz': [h, na, 330.0],
                         'normalized_smiles': [CAFFEINE_A, GLUCOSE, QUERCETIN],
                         'inchikey14': ['RYYVLZVUVIJVGH', 'WQZGKKKJIJFFOK', 'REFJWTPEDVJJIY']})
    meta.to_parquet(inp / 'extlib' / 'ext_meta.parquet', index=False)
    mz = np.zeros((3, 128), np.float32); it = np.zeros((3, 128), np.float32)
    mz[0, :6] = PEAKS; it[0, :6] = INTENS
    mz[1, :6] = PEAKS; it[1, :6] = INTENS
    mz[2, :4] = [301.5, 251.5, 201.5, 151.5]; it[2, :4] = [1, .5, .4, .3]
    np.save(inp / 'extlib' / 'ext_mz.npy', mz)
    np.save(inp / 'extlib' / 'ext_in.npy', it)
    sub = pd.DataFrame({'molecule_id': ['m1', 'm2', 'm3', 'm4'],
                        'smiles': [f'{THEOBROMINE};{QUERCETIN};{CAFFEINE_B}', f'{CAFFEINE_B};{THEOBROMINE}',
                                   f'{THEOBROMINE};{CAFFEINE_B}', f'{QUERCETIN};{GLUCOSE}']})
    sub.to_csv(work / 'submission.csv', index=False)
    pd.DataFrame({'molecule_id': ['m1', 'm2', 'm3', 'm4'], 'library_max': [0.2, 0.2, 0.95, 0.1]}).to_parquet(
        work / 'frozen_candidate_evidence.parquet', index=False)
    return inp, work


def lists(work):
    sub = pd.read_csv(work / 'submission.csv', dtype=str, keep_default_na=False)
    return dict(zip(sub.molecule_id, sub.smiles.str.split(';')))


class KernelTests(unittest.TestCase):
    def test_entropy_by_hand(self):
        m = np.array([100.0, 200.0]); i = np.array([0.5, 0.5])
        self.assertAlmostEqual(ov.calc_entropy(m, i, m, i)[0], 1.0, places=12)
        self.assertEqual(ov.calc_entropy(m, i, m + 1.0, i), (0.0, 0))
        # one shared peak, both halves 0.5: (1*ln1 - 2*0.5*ln0.5)/ln4 = ln2/ln4 = 0.5
        s, n = ov.calc_entropy(m, i, np.array([100.005, 300.0]), i, tol=0.01)
        self.assertEqual(n, 1)
        self.assertAlmostEqual(s, 0.5, places=12)
        # tolerance edge: 0.01 Da matches, 0.0101 does not
        self.assertEqual(ov.calc_entropy(m, i, np.array([100.01, 300.0]), i, tol=0.01)[1], 1)
        self.assertEqual(ov.calc_entropy(m, i, np.array([100.0101, 300.0]), i, tol=0.01)[1], 0)

    def test_entropy_weighting(self):
        # entropy of [0.5, 0.5] is ln2 < 3 -> weight 0.25 + 0.25*ln2, equal peaks stay equal
        mz, it = ov.entropy_prep([200., 100.], [3., 3.])
        np.testing.assert_allclose(mz, [100., 200.]); np.testing.assert_allclose(it, [.5, .5])
        # relative floor 0.002 drops a 0.001 peak
        self.assertEqual(len(ov.entropy_prep([1., 2.], [1., 0.001])[0]), 1)

    def test_adduct_neutral_mass(self):
        h = CAFFEINE_MASS + PROTON
        self.assertAlmostEqual(ov.adduct_neutral_mass(h, '[M+H]+'), CAFFEINE_MASS, places=5)
        self.assertAlmostEqual(ov.adduct_neutral_mass(CAFFEINE_MASS - PROTON, '[M-H]-'), CAFFEINE_MASS, places=5)
        self.assertAlmostEqual(ov.adduct_neutral_mass((CAFFEINE_MASS + 2 * PROTON) / 2, '[M+2H]2+'), CAFFEINE_MASS,
                               places=5)
        self.assertAlmostEqual(ov.adduct_neutral_mass(CAFFEINE_MASS + 22.989218, '[M+Na]+'), CAFFEINE_MASS, places=5)
        self.assertAlmostEqual(ov.adduct_neutral_mass(CAFFEINE_MASS + 44.998201, '[M+HCOO]-'), CAFFEINE_MASS,
                               places=4)
        self.assertAlmostEqual(ov.adduct_neutral_mass(CAFFEINE_MASS - 18.010565 + PROTON, '[M-H2O+H]+'),
                               CAFFEINE_MASS, places=5)
        for bad in ['M+H', '[M+Xx]+', '', None, '[M+H]']:
            self.assertIsNone(ov.adduct_neutral_mass(h, bad), bad)
        self.assertTrue(ov.mass_agrees(None, 10.0))            # cannot judge -> original behaviour
        self.assertFalse(ov.mass_agrees(CAFFEINE_MASS, 180.063388))

    def test_identity_matches_cell38_rule(self):
        s = ov.Structures()
        self.assertEqual(s.identity(CAFFEINE_A), s.identity(CAFFEINE_B))
        self.assertNotEqual(s.identity(CAFFEINE_A), s.identity(THEOBROMINE))
        self.assertIsNone(s.identity('not a smiles'))
        self.assertAlmostEqual(s.exact_mass(CAFFEINE_B), CAFFEINE_MASS, places=4)


class OverlayTests(unittest.TestCase):
    def test_baseline_preset_is_byte_identical_to_cell27(self):
        original = original_cell27()
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            inp_a, work_a = write_tree(Path(a))
            inp_b, work_b = write_tree(Path(b))
            original(work=str(work_a), inp=str(inp_a))
            ov.run(work=str(work_b), inp=str(inp_b), preset='baseline', log=lambda *x: None)
            self.assertEqual((work_a / 'submission.csv').read_bytes(), (work_b / 'submission.csv').read_bytes())
            ja = json.loads((work_a / 'apex_extlib_audit.json').read_text())
            jb = json.loads((work_b / 'apex_extlib_audit.json').read_text())
            ja.pop('elapsed_s'); jb.pop('elapsed_s')
            self.assertEqual(ja, jb)
            got = lists(work_a)
            # m1: caffeine promoted as a new string, the old caffeine (other spelling) stays -> duplicate identity
            self.assertEqual(got['m1'], [CAFFEINE_A, THEOBROMINE, QUERCETIN, CAFFEINE_B])
            # m2: the [M+Na]+ query gets glucose (mass 180.06) at rank 1: certainly wrong
            self.assertEqual(got['m2'][0], GLUCOSE)
            self.assertEqual(got['m3'], [THEOBROMINE, CAFFEINE_B])   # protected by library_max >= 0.90
            self.assertEqual(got['m4'], [QUERCETIN, GLUCOSE])         # no fragment match -> unchanged

    def test_guarded_preset(self):
        with tempfile.TemporaryDirectory() as a:
            inp, work = write_tree(Path(a))
            report = ov.run(work=str(work), inp=str(inp), preset='guarded', log=lambda *x: None)
            got = lists(work)
            self.assertEqual(got['m1'], [CAFFEINE_A, THEOBROMINE, QUERCETIN])     # duplicate identity removed
            self.assertEqual(got['m2'], [CAFFEINE_B, THEOBROMINE])               # wrong-mass promotion blocked
            self.assertEqual(report['promoted'], 1)
            self.assertGreaterEqual(report['mass_guard_skipped_pairs'], 1)
            rows = pd.read_csv(work / 'apex_extlib_promotions.csv')
            self.assertEqual(rows.molecule_id.tolist(), ['m1'])
            self.assertEqual(int(rows.previous_rank.iloc[0]), 3)

    def test_entropy_preset_and_threshold(self):
        with tempfile.TemporaryDirectory() as a:
            inp, work = write_tree(Path(a))
            ov.run(work=str(work), inp=str(inp), preset='entropy070', log=lambda *x: None)
            self.assertEqual(lists(work)['m1'][0], CAFFEINE_A)
        with tempfile.TemporaryDirectory() as a:
            inp, work = write_tree(Path(a))
            before = (work / 'submission.csv').read_bytes()
            ov.run(work=str(work), inp=str(inp), preset='entropy070', log=lambda *x: None, tau=1.01)
            self.assertEqual((work / 'submission.csv').read_bytes(), before)

    def test_missing_inputs_leave_file_untouched(self):
        with tempfile.TemporaryDirectory() as a:
            inp, work = write_tree(Path(a))
            before = (work / 'submission.csv').read_bytes()
            for p in (inp / 'extlib').iterdir():
                p.unlink()
            self.assertIsNone(ov.run(work=str(work), inp=str(inp), preset='entropy070', log=lambda *x: None))
            self.assertEqual((work / 'submission.csv').read_bytes(), before)

    def test_promote_rules(self):
        s = ov.Structures()
        self.assertEqual(ov.promote([THEOBROMINE, CAFFEINE_B], CAFFEINE_A, 'string', s),
                         ([CAFFEINE_A, THEOBROMINE, CAFFEINE_B], 0))
        self.assertEqual(ov.promote([THEOBROMINE, CAFFEINE_B], CAFFEINE_A, 'metric', s),
                         ([CAFFEINE_A, THEOBROMINE], 2))
        full = [f'C{"C" * k}O' for k in range(25)]
        new, before = ov.promote(full, CAFFEINE_A, 'metric', s)
        self.assertEqual((len(new), before, new[-1]), (25, 0, full[23]))
        # unparseable match falls back to the string rule
        self.assertEqual(ov.promote(['CCO'], 'xx', 'metric', s), (['xx', 'CCO'], 0))


if __name__ == '__main__':
    unittest.main()


class CalibrationTests(unittest.TestCase):
    def test_calibration_on_hand_made_tree(self):
        from kaggle_frp5 import overlay_calibration as cal
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp, _ = write_tree(root)
            h, na = CAFFEINE_MASS + PROTON, CAFFEINE_MASS + 22.989218
            train = pd.DataFrame({
                'inchikey14': ['RYYVLZVUVIJVGH', 'RYYVLZVUVIJVGH', 'YAPQBXQYLJRXSA', 'XXXXXXXXXXXXXX'],
                'normalized_smiles': [CAFFEINE_B, CAFFEINE_B, THEOBROMINE, 'CCO'],
                'ingest_lib': ['enveda-180', 'enveda-180', 'enveda-180', 'gnps'],
                'adduct': ['[M+H]+', '[M+Na]+', '[M+H]+', '[M+H]+'],
                'precursor_mz': [h, na, 181.0720, 47.05],
                'ionization_mode': ['positive'] * 4,
                'ms2_mzs': [PEAKS, PEAKS, [163.06, 138.05, 110.06, 67.03], [29.0, 31.0]],
                'ms2_normalized_intensities': [INTENS, INTENS, [1., .6, .3, .2], [1., .5]]})
            train.to_parquet(root / 'train.parquet', index=False)
            summary, table = cal.run(root / 'train.parquet', inp, molecules=10, out=root / 'cal', log=lambda *x: None)
            self.assertEqual((summary['molecules'], summary['known']), (2, 1))
            t = table.set_index(['search', 'tau'])
            # caffeine is promoted correctly in every search; theobromine (novel) never matches
            self.assertEqual(t.loc[('cosine', 0.8), 'as_is_correct'], 1.0)
            self.assertEqual(t.loc[('entropy_guard', 0.7), 'as_is_correct'], 1.0)
            self.assertEqual(t.loc[('cosine', 0.8), 'novel_false'], 0.0)
            # with caffeine's own reference removed, the glucose reference at caffeine's [M+Na]+ m/z is promoted
            # unless the mass guard is on
            self.assertEqual(t.loc[('cosine', 0.8), 'truth_removed_false'], 1.0)
            self.assertEqual(t.loc[('cosine_guard', 0.8), 'truth_removed_false'], 0.0)
            self.assertEqual(t.loc[('entropy_guard', 0.7), 'truth_removed_false'], 0.0)
            self.assertTrue((root / 'cal' / 'best_matches.csv').exists())


class GuardConditionTests(unittest.TestCase):
    def test_protonated_and_salt_forms_get_neutral_mass(self):
        s = ov.Structures()
        self.assertAlmostEqual(s.exact_mass('C[NH+](C)C'), s.exact_mass('CN(C)C'), places=6)
        self.assertEqual(s.identity('C[NH+](C)C'), s.identity('CN(C)C'))      # metric treats them as one answer
        self.assertAlmostEqual(s.exact_mass('CC(=O)[O-].[Na+]'), s.exact_mass('CC(=O)O'), places=6)
        # trimethylamine [M+H]+ at 60.08078: the protonated library spelling passes the guard
        q = ov.adduct_neutral_mass(59.073499 + PROTON, '[M+H]+')
        self.assertTrue(ov.mass_agrees(q, s.exact_mass('C[NH+](C)C')))
        # permanent cation [M]+ : electron mass is inside the tolerance
        self.assertTrue(ov.mass_agrees(ov.adduct_neutral_mass(74.096426, '[M]+'), s.exact_mass('C[N+](C)(C)C')))

    def test_wrong_adduct_label_is_where_the_guard_can_cost(self):
        # caffeine measured as [M+Na]+ but labelled [M+H]+: the label's neutral mass is 21.98 Da too high, so the
        # guard blocks the correct caffeine reference that the original overlay (m/z only) would promote.
        s = ov.Structures()
        q = ov.adduct_neutral_mass(CAFFEINE_MASS + 22.989218, '[M+H]+')
        self.assertFalse(ov.mass_agrees(q, s.exact_mass(CAFFEINE_A)))

    def test_unparseable_reference_is_skipped(self):
        o = np.argsort(PEAKS)                       # loaders sort peaks by m/z; the kernels rely on it
        mz, it = np.array(PEAKS)[o], np.array(INTENS)[o]
        refs = [(1, 195.0877, mz, it, '', 'C1CC', 194.08), (1, 195.0877, mz, it * 0.9, '', CAFFEINE_A, 194.08)]
        sorted_refs, prec = ov.sort_refs(refs)
        q = [dict(mz=mz, it=it, prec=195.0877, mode=1, adduct='[M+H]+',
                  neutral=CAFFEINE_MASS)]
        s = ov.Structures()
        base = ov.best_match(q, sorted_refs, prec, ov.PRESETS['baseline'])
        guarded = ov.best_match(q, sorted_refs, prec, ov.PRESETS['guarded'], s)
        self.assertEqual(base[2], 'C1CC')            # original keeps the first equal-score reference
        self.assertEqual(guarded[2], CAFFEINE_A)
