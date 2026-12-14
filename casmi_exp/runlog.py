"""Seeds, provenance (git, versions, data checksums) and the cross-run experiment log."""
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path

import numpy as np

PACKAGES = ['numpy', 'pandas', 'scipy', 'pyarrow', 'rdkit', 'scikit-learn', 'torch', 'matplotlib']
LOG_FIELDS = ['run_id', 'started_utc', 'name', 'method', 'params', 'protocol', 'split', 'data_kind',
              'molecules', 'mrr', 'mrr_ci_low', 'mrr_ci_high', 'top1', 'top5', 'top25',
              'truth_in_library_window', 'conditional_mrr', 'runtime_s', 'git_commit', 'git_dirty',
              'config_hash']


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault('PYTHONHASHSEED', str(seed))  # recorded; effective only for children
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def _git(*args):
    try:
        return subprocess.run(['git', *args], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parents[1]).stdout.strip()
    except Exception:
        return None


def file_digest(path, limit=None):
    """SHA256 of a file (first ``limit`` bytes for very large files, recorded as such)."""
    path = Path(path)
    if not path.exists():
        return None
    h = hashlib.sha256()
    read = 0
    with path.open('rb') as handle:
        while chunk := handle.read(1 << 20):
            h.update(chunk)
            read += len(chunk)
            if limit and read >= limit:
                break
    return {'sha256': h.hexdigest(), 'bytes': path.stat().st_size,
            'partial': bool(limit and read < path.stat().st_size)}


def environment(config):
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    data = {}
    for key, value in config['data'].items():
        if value:
            data[key] = file_digest(value, limit=256 << 20)
    marker = Path(config['data']['train']).parent / 'SYNTHETIC.json'
    return {'git_commit': _git('rev-parse', 'HEAD'), 'git_branch': _git('rev-parse', '--abbrev-ref', 'HEAD'),
            'git_dirty': bool(_git('status', '--porcelain', '--untracked-files=no')),
            'python': platform.python_version(), 'platform': platform.platform(),
            'cpu_count': os.cpu_count(), 'packages': versions, 'data_files': data,
            'data_kind': 'synthetic' if marker.exists() else 'real',
            'synthetic_marker': json.loads(marker.read_text()) if marker.exists() else None,
            'threads': {k: os.environ.get(k) for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS']}}


class Timer:
    def __init__(self):
        self.stages = {}

    @contextmanager
    def stage(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name] = round(self.stages.get(name, 0) + time.perf_counter() - start, 3)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n')


def append_log(root, row):
    path = Path(root) / 'experiment_log.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open('a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS, extrasaction='ignore')
        if new:
            writer.writeheader()
        writer.writerow(row)
