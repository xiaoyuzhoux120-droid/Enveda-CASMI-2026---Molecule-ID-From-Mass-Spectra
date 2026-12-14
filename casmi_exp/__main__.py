"""CLI: python -m casmi_exp {synth,run,ablate,suite,compare,audit-keys} ..."""
import argparse
import json

from casmi_exp import config as cfg


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m casmi_exp')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('synth', help='generate a SYNTHETIC CASMI-shaped dataset')
    p.add_argument('--out', default='data_synthetic')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--molecules', type=int, default=3000)
    p.add_argument('--test-molecules', type=int, default=200)
    p.add_argument('--decoys', type=int, default=1500)
    for name in ['run', 'ablate']:
        p = sub.add_parser(name)
        p.add_argument('--config', required=True)
        p.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                       help='dotted override, value parsed as JSON when possible')
        p.add_argument('--label')
        if name == 'run':
            p.add_argument('--keep-work', action='store_true')
    p = sub.add_parser('suite')
    p.add_argument('spec')
    p.add_argument('--output-root')
    p = sub.add_parser('compare')
    p.add_argument('runs', nargs='+')
    p.add_argument('--output', required=True)
    p = sub.add_parser('audit-keys', help='check supplied inchikey14 against RDKit keys of normalized_smiles')
    p.add_argument('--train', default='data/train.parquet')
    p.add_argument('--sample', type=int, default=20000)
    p = sub.add_parser('paired', help='paired bootstrap differences between runs (A minus B)')
    p.add_argument('--suite-runs', required=True, help='suite_runs.json mapping label -> run dir')
    p.add_argument('--pair', action='append', required=True, metavar='LABEL_A:LABEL_B')
    p.add_argument('--output', required=True)
    p = sub.add_parser('neural-smoke', help='train a few-epoch SYNTHETIC checkpoint and write recipes')
    p.add_argument('--data', default='data_synthetic')
    p.add_argument('--out', default='artifacts/neural_smoke/synthetic')
    p.add_argument('--architecture', default='metadata')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--seconds', type=float, default=300)
    p = sub.add_parser('real-audit', help='offline audit + validation of the real data (no test predictions)')
    p.add_argument('--data-dir', default='data')
    p.add_argument('--external', default='external/coconut_structures.parquet')
    p.add_argument('--out-root', default='reports/audit')
    p.add_argument('--max-query-molecules', type=int, default=300)
    p.add_argument('--no-validation', action='store_true', help='only the data audit')
    p.add_argument('--recipe', action='append', default=[], help='frozen neural recipe(s), evaluated on holdout')
    p.add_argument('--hash-limit', type=int, default=None, help='hash only the first N bytes of each file')
    p.add_argument('--synthetic-smoke', action='store_true', help='allow SYNTHETIC data; output filed as synthetic')
    sub.add_parser('build-kaggle-notebook', help='regenerate kaggle_audit/casmi_offline_audit.ipynb')
    p = sub.add_parser('audit-copies', help='count byte-identical spectra across sources')
    p.add_argument('--train', default='data/train.parquet')
    p.add_argument('--query-source', default='enveda-np-examples')
    args = parser.parse_args(argv)

    if args.command == 'synth':
        from casmi_exp.synthetic import generate
        print(json.dumps(generate(args.out, args.seed, args.molecules, args.test_molecules, args.decoys), indent=2))
    elif args.command == 'run':
        from casmi_exp.runner import execute
        execute(cfg.load(args.config, args.set), args.label, args.keep_work)
    elif args.command == 'ablate':
        from casmi_exp.runner import ablate
        _, confirmation = ablate(cfg.load(args.config, args.set), args.label)
        print(json.dumps(confirmation, indent=2, default=str))
    elif args.command == 'suite':
        from casmi_exp.runner import suite
        print(json.dumps(suite(args.spec, args.output_root), indent=2))
    elif args.command == 'compare':
        from casmi_exp.runner import compare
        print(compare(args.runs, args.output).to_string(index=False))
    elif args.command == 'audit-keys':
        from casmi_exp.audit import audit_keys
        print(json.dumps(audit_keys(args.train, args.sample), indent=2))
    elif args.command == 'paired':
        import pandas as pd
        from casmi_exp.metrics import paired_difference
        runs = json.loads(open(args.suite_runs).read())
        rows = []
        for pair in args.pair:
            a, b = pair.split(':')
            d = paired_difference(pd.read_csv(f'{runs[a]}/per_molecule.csv'), pd.read_csv(f'{runs[b]}/per_molecule.csv'))
            rows.append({'a': a, 'b': b, 'molecules': d['molecules'], 'mrr_difference': d['difference'],
                         'ci95_low': d['ci95'][0], 'ci95_high': d['ci95'][1]})
        table = pd.DataFrame(rows)
        table.to_csv(args.output, index=False)
        print(table.to_string(index=False))
    elif args.command == 'neural-smoke':
        from casmi_exp.neural_smoke import build
        result = build(args.data, args.out, args.architecture, args.epochs, args.seconds)
        print(json.dumps({k: v for k, v in result.items() if k != 'training'}, indent=2))
    elif args.command == 'real-audit':
        import sys
        from casmi_exp.offline_audit import MissingInputs
        from casmi_exp.real_audit import run
        try:
            root, _ = run(args.data_dir, args.external, args.out_root, args.max_query_molecules,
                          not args.no_validation, args.recipe, args.synthetic_smoke, args.hash_limit)
        except MissingInputs as error:
            print(error, file=sys.stderr)
            sys.exit(2)
        print(f'audit written to {root}')
    elif args.command == 'build-kaggle-notebook':
        from casmi_exp.kaggle_notebook import build
        print(build())
    elif args.command == 'audit-copies':
        from casmi_exp.audit import audit_copies
        print(json.dumps(audit_copies(args.train, args.query_source), indent=2))


if __name__ == '__main__':
    main()
