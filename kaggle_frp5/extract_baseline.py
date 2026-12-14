"""Rebuild the FRP5 (public 0.495) notebook from the analog notebook kept on branch
claude/project-thread-me8ldr, and record per-cell SHA-256 so variants can prove which cells changed.

The analog notebook (submission 58847301, public 0.495) is FRP5 plus two appended cells (Ours - 4,
markdown + code). Dropping them gives FRP5's cell sequence. Its code cells were reported byte-identical
to submission 58552147; that claim comes from the notebook text and the me8ldr report, and is not
re-verified against Kaggle here (no Kaggle access in this container).

    python kaggle_frp5/extract_baseline.py            # writes kaggle_frp5/baseline/ and checks the manifest
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SOURCE_REF = 'origin/claude/project-thread-me8ldr'
SOURCE_PATH = 'research/spectral_matching/kaggle_analog_v1/casmi26-nightly-analog-20261124.ipynb'
SOURCE_META = 'research/spectral_matching/kaggle_analog_v1/kernel-metadata.json'
OUT = HERE / 'baseline'
ANALOG_CELLS = 2                      # trailing markdown + code cell added by the analog layer


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def git_show(ref_path):
    return subprocess.run(['git', '-C', str(REPO), 'show', ref_path], check=True, capture_output=True).stdout


def cell_source(cell):
    return ''.join(cell['source'])


def manifest(nb):
    return [{'index': i, 'type': c['cell_type'], 'sha256': sha(cell_source(c)), 'chars': len(cell_source(c)),
             'first_line': cell_source(c).splitlines()[0][:100] if cell_source(c) else ''}
            for i, c in enumerate(nb['cells'])]


def build(ref=SOURCE_REF):
    raw = git_show(f'{ref}:{SOURCE_PATH}')
    analog = json.loads(raw)
    tail = analog['cells'][-ANALOG_CELLS:]
    if not cell_source(tail[0]).startswith('## Ours · 4') or 'Ours · 4' not in cell_source(tail[1]):
        raise SystemExit('unexpected tail cells: the analog notebook layout changed')
    nb = dict(analog, cells=analog['cells'][:-ANALOG_CELLS])
    meta = json.loads(git_show(f'{ref}:{SOURCE_META}'))
    meta.update(id='xiaoyuzhoux120/casmi26-nightly-frp5-20261119', title='CASMI26 Nightly FRP5 20261119',
                code_file='casmi26-nightly-frp5-20261119.ipynb')
    OUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(nb, ensure_ascii=False, indent=1) + '\n'
    (OUT / meta['code_file']).write_text(text, encoding='utf-8')
    (OUT / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    info = {
        'source': {'ref': ref, 'commit': subprocess.run(['git', '-C', str(REPO), 'rev-parse', ref], check=True,
                                                         capture_output=True, text=True).stdout.strip(),
                   'path': SOURCE_PATH, 'sha256': hashlib.sha256(raw).hexdigest(),
                   'dropped_trailing_cells': ANALOG_CELLS},
        'notebook_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
        'cells': manifest(nb),
    }
    (OUT / 'cells_manifest.json').write_text(json.dumps(info, indent=1, ensure_ascii=False) + '\n')
    return OUT / meta['code_file'], info


def write_cells(target):
    """Write every code cell of the rebuilt baseline as cellNN.py (used by the layer-review reproductions)."""
    nb = json.loads((OUT / 'casmi26-nightly-frp5-20261119.ipynb').read_text(encoding='utf-8'))
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] == 'code':
            (target / f'cell{i:02d}.py').write_text(cell_source(c), encoding='utf-8')
    return target


if __name__ == '__main__':
    args = sys.argv[1:]
    if args[:1] == ['--cells']:
        print(write_cells(args[1]))
        raise SystemExit
    path, info = build(args[0] if args else SOURCE_REF)
    code = [c for c in info['cells'] if c['type'] == 'code']
    print(f'{path} ({len(info["cells"])} cells, {len(code)} code) sha256 {info["notebook_sha256"][:16]}')
