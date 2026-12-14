"""Build a SYNTHETIC neural recipe to smoke-test the frozen-recipe path end to end.

Uses the repository's own casmi_ml.data.prepare and casmi_ml.training.train on a
synthetic data directory (must carry SYNTHETIC.json), then writes both recipe
formats that casmi_exp.neural understands. The checkpoint is a few-epoch model on
simulated spectra: its scores say nothing about the historical checkpoints.
"""
import json
from pathlib import Path

from casmi_exp.neural import sha256_file


def build(data_dir, out, architecture='metadata', epochs=3, seconds=300, threads=4):
    data_dir, out = Path(data_dir), Path(out)
    if not (data_dir / 'SYNTHETIC.json').exists():
        raise ValueError(f'{data_dir} is not marked synthetic; neural-smoke only trains on synthetic data')
    if 'synthetic' not in str(out).lower():
        raise ValueError('neural-smoke output directory must contain "synthetic" in its path')
    from casmi_ml.data import prepare
    from casmi_ml.training import train
    root = out / 'casmi_ml_root'
    coconut = data_dir / 'coconut_structures.parquet'
    if not (root / 'manifest.json').exists():
        prepare(data_dir / 'train.parquet', root)
    run_dir = root / 'runs' / f'{architecture}_42'
    result = train(root, {'architecture': architecture, 'seed': 42, 'epochs': epochs, 'lr': 0.001},
                   run_dir, coconut, seconds=seconds, threads=threads)
    checkpoint = run_dir / 'model.pt'
    marker = {'synthetic': True, 'warning': 'Few-epoch checkpoint on simulated spectra; smoke test only.',
              'data_marker': json.loads((data_dir / 'SYNTHETIC.json').read_text())}
    (out / 'SYNTHETIC.json').write_text(json.dumps(marker, indent=2) + '\n')
    relative = str(checkpoint.relative_to(out))
    selection = {'synthetic': True, 'checkpoints': [relative], 'checkpoint_sha256s': [sha256_file(checkpoint)],
                 'architectures': [architecture], 'neural_weight': 0.75,
                 'deployment_mode': 'confidence_guarded', 'confidence_threshold': 0.65,
                 'training_result': {k: result.get(k) for k in ['epochs', 'best_epoch', 'stop_reason']}}
    deployment = {'synthetic': True, 'config': {'name': 'synthetic_smoke', 'kind': 'free_top1',
                                                'base': 'coconut15', 'threshold': 0.5, 'weight': 0.75},
                  'checkpoint': relative, 'checkpoint_sha256': sha256_file(checkpoint),
                  'encoder_family': 'fingerprint', 'refit': False}
    (out / 'selection.json').write_text(json.dumps(selection, indent=2) + '\n')
    (out / 'deployment_recipe.json').write_text(json.dumps(deployment, indent=2) + '\n')
    return {'selection': str(out / 'selection.json'), 'deployment': str(out / 'deployment_recipe.json'),
            'checkpoint': str(checkpoint), 'checkpoint_sha256': selection['checkpoint_sha256s'][0],
            'training': result}
