"""Build kaggle_audit/casmi_offline_audit.ipynb from casmi_exp/offline_audit.py.

The notebook is for a person to run manually inside an existing Kaggle session with the
competition data and the COCONUT dataset attached and internet off. It only writes
audit files under /kaggle/working/casmi_offline_audit; it creates no predictions,
reads no credentials and calls no Kaggle API. Nothing here uploads or runs it.
"""
import json
from pathlib import Path

SOURCE = Path(__file__).with_name('offline_audit.py')
NOTEBOOK = Path(__file__).resolve().parents[1] / 'kaggle_audit' / 'casmi_offline_audit.ipynb'


def embedded_source():
    text = SOURCE.read_text()
    marker = "\nif __name__ == '__main__':"
    return text[:text.index(marker)].rstrip() + '\n'  # argparse block would read kernel argv


def notebook():
    intro = [
        '# CASMI 2026 offline data audit (manual run)\n', '\n',
        'Run manually in an existing Kaggle notebook session. **Attach** the competition data and the\n',
        '`coconut_structures.parquet` dataset; keep **internet off**; CPU is enough.\n', '\n',
        'This notebook does not train, rank, write a submission, read credentials or call the Kaggle API.\n',
        'It writes `audit.json`, `SUMMARY.md` and CSVs to `/kaggle/working/casmi_offline_audit/`.\n', '\n',
        'Compare `sort_determinism.*.default_argsort_sha256` with the same audit run locally on identical\n',
        'inputs (`input_sha256` equal): a difference shows that equal-mass ties are ordered differently in\n',
        'the two environments. Structure-key checks need RDKit; without it they are reported as skipped.\n',
        'Source: `casmi_exp/offline_audit.py` (embedded verbatim below, minus its command-line block).\n']
    run_cell = [
        "report = run(data_dir=None, external=None, out='/kaggle/working/casmi_offline_audit',\n",
        "             hash_limit=None, search_kaggle=True)\n",
        "print(summary_markdown(report))\n"]
    cells = [{'cell_type': 'markdown', 'metadata': {}, 'source': intro},
             {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
              'source': embedded_source().splitlines(True)},
             {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': run_cell}]
    return {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python',
                                                        'name': 'python3'}},
            'nbformat': 4, 'nbformat_minor': 5}


def build(path=NOTEBOOK):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook(), indent=1, ensure_ascii=False) + '\n')
    return path
