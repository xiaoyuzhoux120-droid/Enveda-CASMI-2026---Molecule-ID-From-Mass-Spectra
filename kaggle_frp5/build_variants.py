"""Build FRP5 variant notebooks that differ from the 0.495 baseline only in the code cells listed in CELL_CHANGES
(27: extlib rank-1 overlay via kaggle_frp5/overlay_v2.py; 38: resilient checks; 22: F2/F4 via cell_patches.py). Nothing is pushed to Kaggle: the user
uploads and runs these by hand (see kaggle_frp5/README.md).

    python kaggle_frp5/build_variants.py      # writes kaggle_frp5/variants/<name>/ and variants/manifest.json
"""
import ast
import copy
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE / 'baseline' / 'casmi26-nightly-frp5-20261119.ipynb'
BASE_META = HERE / 'baseline' / 'kernel-metadata.json'
OUT = HERE / 'variants'
OVERLAY_CELL = 27
CHECKS_CELL = 38
MERGE_CELL = 22
# cell 38 lines (1-based) whose assert becomes a recorded warning: input pins, layer configuration and layer status.
# Kept as asserts: RDKit version, columns/row coverage, SMILES validity, list length and metric-identity uniqueness,
# and "checks never change the ranking" - the properties of the file that is scored.
SOFT_ASSERT_LINES = (35, 37, 38, 39, 40, 41, 42, 45, 46, 47, 48, 49, 51, 52, 53, 54)
REPORT_LINES = (56, 57, 58)
VARIANTS = {
    'guarded': ('casmi26-frp5-overlay-guarded-20261214',
                'Original cosine overlay (sqrt cosine 0.015 Da, TAU 0.80) plus two rank-1 safety rules: no promotion '
                'of a structure whose mass disagrees with the query neutral mass, and removal of every existing entry '
                'with the promoted structure\'s metric identity.'),
    'entropy070': ('casmi26-frp5-overlay-entropy070-20261214',
                   'Weighted spectral entropy (0.01 Da) with TAU 0.70 instead of sqrt cosine TAU 0.80, plus the same '
                   'two safety rules. TAU chosen on the train.parquet overlay calibration (research/spectral_matching).'),
    'resilient': ('casmi26-frp5-resilient-checks-20261214',
                  'Cell 38 only: assertions on input pins and layer status (network, FR 3-25, P5 applied) are recorded as '
                  'warnings in release_validation.json instead of stopping the notebook. If every layer applies, the '
                  'submission is byte-identical to the 0.495 run; if one fails, a valid earlier-layer file is scored '
                  'instead of a failed run. Format and metric-identity assertions are unchanged.'),
    'guarded_resilient': ('casmi26-frp5-guarded-resilient-20261214',
                          'The guarded overlay (cell 27) and the resilient checks (cell 38) together.'),
    'entropy070_resilient': ('casmi26-frp5-entropy070-resilient-20261214',
                             'The entropy070 overlay (cell 27) and the resilient checks (cell 38) together.'),
    'cell22fix_resilient': ('casmi26-frp5-cell22fix-resilient-20261214',
                            'Cell 22 (layer review F2, F4; kaggle_frp5/cell_patches.py) with the resilient checks: '
                            'entries with an unparseable SMILES or a repeated metric identity are dropped from the merged '
                            'list (in the original they make cell 38 stop a competition rerun), and LOTUS fill takes a '
                            'molecule\'s neutral mass from its first spectrum with a finite mass. F3 (water-loss adducts '
                            'in cell 21) is not enabled. Byte-identical cell-22 output where neither case occurs.'),
}
CELL_CHANGES = {'guarded': {OVERLAY_CELL: 'guarded'}, 'entropy070': {OVERLAY_CELL: 'entropy070'},
                'resilient': {CHECKS_CELL: 'resilient'},
                'guarded_resilient': {OVERLAY_CELL: 'guarded', CHECKS_CELL: 'resilient'},
                'entropy070_resilient': {OVERLAY_CELL: 'entropy070', CHECKS_CELL: 'resilient'},
                'cell22fix_resilient': {MERGE_CELL: 'f2f4', CHECKS_CELL: 'resilient'}}


def merge_cell(old):
    import importlib.util
    spec = importlib.util.spec_from_file_location('frp5_cell_patches', HERE / 'cell_patches.py')
    cp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp)
    return ('# FRP5 cell 22 with layer-review fixes F2 and F4 (kaggle_frp5/cell_patches.py); F3 stays off.\n'
            'PXM_F2_FILTER = True\nPXM_F4_FIRST_FINITE_NM = True\n' + cp.patch_cell22(old))


def resilient_checks(src):
    lines = src.split('\n')
    for n in SOFT_ASSERT_LINES:
        line = lines[n - 1]
        indent = line[:len(line) - len(line.lstrip())]
        node = ast.parse(line.strip()).body[0]
        assert isinstance(node, ast.Assert), (n, line)
        test = ast.get_source_segment(line.strip(), node.test)
        lines[n - 1] = f'{indent}_rel_check(lambda: ({test}), {test[:80]!r})'
    report = [lines[n - 1] for n in REPORT_LINES]
    assert report[0].startswith('_rel_report=') and report[2].startswith('print(')
    report[0] = report[0].replace("'metric_identity_duplicates':0,", "'metric_identity_duplicates':0,'soft_check_failures':_rel_soft,", 1)
    assert 'soft_check_failures' in report[0]
    block = ['try:'] + ['    ' + r for r in report] + [
        'except Exception as _rel_exc:',
        "    print('FRP5 checks: report not written:', type(_rel_exc).__name__, _rel_exc, flush=True)",
        "print('FRP5 soft check failures:', len(_rel_soft), _rel_soft[:5], flush=True)"]
    lines[REPORT_LINES[0] - 1:REPORT_LINES[-1]] = block
    helper = ['_rel_soft = []', 'def _rel_check(fn, what):',
              '    try:', '        ok = bool(fn())', '    except Exception as exc:',
              "        ok = False; what = f'{what} ({type(exc).__name__}: {exc})'",
              '    if not ok:', "        _rel_soft.append(what); print('FRP5 soft check failed:', what, flush=True)"]
    first_assert = next(i for i, l in enumerate(lines) if l.startswith('assert '))
    lines[first_assert:first_assert] = helper
    return '\n'.join(lines)


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def module_source():
    return (HERE / 'overlay_v2.py').read_text(encoding='utf-8')


def overlay_cell(preset):
    src = module_source()
    return (
        f"# ===== FRP5 extlib rank-1 overlay v2 (preset {preset!r}); replaces the original 0.500 APEX OVERLAY cell =====\n"
        "# Source: kaggle_frp5/overlay_v2.py, pinned by SHA-256. Any error leaves submission.csv unchanged.\n"
        "import hashlib as _ov2_hashlib, types as _ov2_types\n"
        f"_OV2_SRC = {src!r}\n"
        f"_OV2_SHA256 = {sha(src)!r}\n"
        f"_OV2_PRESET = {preset!r}\n"
        "assert _ov2_hashlib.sha256(_OV2_SRC.encode('utf-8')).hexdigest() == _OV2_SHA256, 'overlay_v2 source pin'\n"
        "try:\n"
        "    _ov2 = _ov2_types.ModuleType('frp5_overlay_v2')\n"
        "    exec(compile(_OV2_SRC, 'frp5_overlay_v2', 'exec'), _ov2.__dict__)\n"
        "    _ov2.run(preset=_OV2_PRESET)\n"
        "except Exception:\n"
        "    import traceback\n"
        "    traceback.print_exc()\n"
        "    print('[apex-extlib] overlay v2 failed; existing submission preserved.')\n")


def build():
    base = json.loads(BASELINE.read_text(encoding='utf-8'))
    original = ''.join(base['cells'][OVERLAY_CELL]['source'])
    assert original.startswith('# ===== 0.500 APEX OVERLAY'), 'baseline cell 27 is not the overlay'
    assert ''.join(base['cells'][CHECKS_CELL]['source']).startswith('# Reproduction checks only'), 'cell 38 moved'
    assert ''.join(base['cells'][MERGE_CELL]['source']).startswith('LIB_MAX = {}'), 'cell 22 moved'
    meta = json.loads(BASE_META.read_text())
    manifest = {'baseline_notebook_sha256': hashlib.sha256(BASELINE.read_bytes()).hexdigest(),
                'overlay_v2_sha256': sha(module_source()), 'variants': {}}
    for preset, (slug, note) in VARIANTS.items():
        nb = copy.deepcopy(base)
        for index, change in CELL_CHANGES[preset].items():
            cell = nb['cells'][index]
            old = ''.join(cell['source'])
            if index == OVERLAY_CELL:
                new = overlay_cell(change)
            elif index == MERGE_CELL:
                new = merge_cell(old)
            else:
                new = resilient_checks(old)
            cell['source'] = new.splitlines(keepends=True)
            cell['outputs'] = []
            cell['execution_count'] = None
        nb['cells'].insert(0, {'cell_type': 'markdown', 'metadata': {}, 'source': [
            f'# FRP5 variant `{preset}` (not a scored notebook)\n\n',
            f'{note}\n\n',
            'Every other code cell is byte-identical to the public-0.495 FRP5 notebook '
            '(`kaggle_frp5/variants/manifest.json` lists the hashes). Built by `kaggle_frp5/build_variants.py`. '
            'Synthetic tests only; no leaderboard result exists for this variant.\n']})
        d = OUT / preset
        d.mkdir(parents=True, exist_ok=True)
        text = json.dumps(nb, ensure_ascii=False, indent=1) + '\n'
        (d / f'{slug}.ipynb').write_text(text, encoding='utf-8')
        m = dict(meta, id=f'xiaoyuzhoux120/{slug}', title=slug.replace('-', ' ').title(), code_file=f'{slug}.ipynb',
                 is_private=True)
        (d / 'kernel-metadata.json').write_text(json.dumps(m, indent=2) + '\n')
        changed = [i for i, (a, b) in enumerate(zip(base['cells'], nb['cells'][1:]))
                   if a['cell_type'] == 'code' and ''.join(a['source']) != ''.join(b['source'])]
        manifest['variants'][preset] = {'notebook': str((d / f'{slug}.ipynb').relative_to(HERE.parent)),
                                        'sha256': sha(text), 'changed_baseline_code_cells': changed, 'note': note}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    return manifest




CAL_SLUG = 'casmi26-frp5-overlay-calibration-20261214'


def calibration_notebook():
    """Manual Kaggle notebook (CPU, internet off): calibrate the overlay on the attached real libraries.
    Attach the competition data plus the two overlay libraries of FRP5 (extlib GNPS rebuild, MassBank harmonized)."""
    files = {name: (HERE / name).read_text(encoding='utf-8') for name in ['overlay_v2.py', 'overlay_calibration.py',
                                                                     'adduct_mass_calibration.py']}
    setup = ['import hashlib, sys\nfrom pathlib import Path\n', "CODE = Path('/kaggle/working/frp5cal')\n",
             'CODE.mkdir(parents=True, exist_ok=True)\n']
    for name, text in files.items():
        setup.append(f'_src = {text!r}\n')
        setup.append(f"assert hashlib.sha256(_src.encode('utf-8')).hexdigest() == {sha(text)!r}\n")
        setup.append(f"(CODE / {name!r}).write_text(_src, encoding='utf-8')\n")
    setup.append('sys.path.insert(0, str(CODE))\n')
    run = ("import glob\nimport overlay_calibration as cal\n"
           "trains = sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=lambda p: ('mass-spectra' not in p.lower(), len(p)))\n"
           "assert trains, 'attach the competition data (train.parquet)'\n"
           "print('train:', trains[0])\n"
           "summary, table = cal.run(trains[0], '/kaggle/input', molecules=600, seed=20261214,\n"
           "                         out='/kaggle/working/overlay_calibration')\n")
    run_adduct = ("import adduct_mass_calibration as amc\n"
                  "# label-vs-formula mass error per adduct: mass-guard cost bound and cell-21 band fit (layer review F3)\n"
                  "amc.run(trains[0], '/kaggle/working/adduct_mass')\n")
    md = ('# FRP5 overlay calibration on the real attached libraries (read-only)\n\n'
          'Measures how often the extlib rank-1 overlay promotes the right structure (train timsTOF molecules whose '
          'structure is in the library), and how often it promotes a wrong one (truth removed / novel structures), '
          'for the current sqrt-cosine TAU 0.80 rule and the weighted-entropy and mass-guard variants. '
          'No submission file is written; no internet or credentials are needed.\n\n'
          '1. Add inputs: the competition data, `taeyangg4/casmi26-extlib-gnps-full` and '
          '`samartalwar/casmi-2026-spectral-library-massbankharmonized` (the overlay\'s two libraries in FRP5).\n'
          '2. CPU session is enough; run all. Expect minutes to tens of minutes for 600 molecules.\n'
          '3. Download `/kaggle/working/overlay_calibration/` (summary.json, calibration_table.csv, '
          'best_matches.csv) and `/kaggle/working/adduct_mass/` (summary.json, adduct_mass_table.csv) and keep them '
          'under `reports/frp5_overlay/real/` in the repository.\n')
    nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': md.splitlines(keepends=True)},
                    {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                     'source': setup},
                    {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                     'source': run.splitlines(keepends=True)},
                    {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                     'source': run_adduct.splitlines(keepends=True)}],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
          'nbformat': 4, 'nbformat_minor': 5}
    d = HERE / 'calibration'
    d.mkdir(exist_ok=True)
    text = json.dumps(nb, indent=1) + '\n'
    (d / f'{CAL_SLUG}.ipynb').write_text(text, encoding='utf-8')
    meta = {'id': f'xiaoyuzhoux120/{CAL_SLUG}', 'title': 'CASMI26 FRP5 Overlay Calibration 20261214',
            'code_file': f'{CAL_SLUG}.ipynb', 'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
            'enable_gpu': False, 'enable_tpu': False, 'enable_internet': False,
            'dataset_sources': ['taeyangg4/casmi26-extlib-gnps-full',
                                'samartalwar/casmi-2026-spectral-library-massbankharmonized'],
            'competition_sources': ['enveda-CASMI26-molecule-id-mass-spectra'], 'kernel_sources': []}
    (d / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return d / f'{CAL_SLUG}.ipynb'


if __name__ == '__main__':
    print(json.dumps(build(), indent=1))
    print(calibration_notebook())
