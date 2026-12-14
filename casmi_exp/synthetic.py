"""SYNTHETIC CASMI-shaped data for pipeline validation only.

Nothing generated here is real mass spectrometry data. Molecules are combinatorial
RDKit structures (many positional isomers share a formula); spectra are simulated
from single-bond cleavages with structure-dependent intensities, collision-energy
dependence, m/z jitter, dropped peaks and noise peaks. The schema follows the
columns the repository reads from the competition ``train.parquet``/``test.parquet``.
Every output directory carries ``SYNTHETIC.json``; results computed on it must be
labelled synthetic and must never be quoted as competition or proxy scores.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')

CORES = ['c1ccccc1', 'c1ccncc1', 'C1CCCCC1', 'c1ccc2ccccc2c1', 'c1ccoc1', 'C1CCNCC1',
         'c1cc2ccccc2o1', 'O=c1ccc2ccccc2o1']
SUBSTITUENTS = ['O', 'OC', 'C', 'N', 'Cl', 'C(=O)O', 'C(C)=O', 'F', 'CC', 'C#N', 'OCC', 'S',
                'C(=O)OC', 'CO', 'NC(C)=O']
LINKERS = ['C', 'CC', 'C(=O)', 'O', 'C=C', 'C(=O)N']
ADDUCTS = {  # adduct: (mass shift, mode, sampling weight)
    '[M+H]+': (1.007276466621, 'positive', .52), '[M+Na]+': (22.989218, 'positive', .12),
    '[M+NH4]+': (18.033825553, 'positive', .05), '[M-H]-': (-1.007276466621, 'negative', .24),
    # Spellings absent from baseline.ADDUCT_MASS: exercise the unsupported-adduct path.
    '[M+H-H2O]+': (1.007276466621 - 18.01056468403, 'positive', .04),
    '[M+2H]2+': (None, 'positive', .03),
}
INSTRUMENTS = {'Orbitrap': 3., 'QTOF': 8., 'IonTrap': 25.}  # m/z jitter sd, ppm
PROTON = 1.007276466621


def _attach(mol, atom_idx, smiles):
    sub = Chem.MolFromSmiles(smiles)
    combined = Chem.RWMol(Chem.CombineMols(mol, sub))
    combined.AddBond(atom_idx, mol.GetNumAtoms(), Chem.BondType.SINGLE)
    out = combined.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return None
    return out


def _sites(mol):
    return [a.GetIdx() for a in mol.GetAtoms() if a.GetTotalNumHs() > 0 and a.GetSymbol() in 'CN']


def generate_structures(n, rng):
    found = {}
    attempts = 0
    while len(found) < n and attempts < n * 40:
        attempts += 1
        mol = Chem.MolFromSmiles(CORES[rng.integers(len(CORES))])
        if rng.random() < .3:  # two-ring molecules widen the mass range
            linker = Chem.MolFromSmiles(LINKERS[rng.integers(len(LINKERS))] + CORES[rng.integers(len(CORES))].replace('1', '9').replace('2', '8'))
            sites = _sites(mol)
            if linker is None or not sites:
                continue
            combined = Chem.RWMol(Chem.CombineMols(mol, linker))
            combined.AddBond(int(rng.choice(sites)), mol.GetNumAtoms(), Chem.BondType.SINGLE)
            mol = combined.GetMol()
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                continue
        for _ in range(int(rng.integers(1, 4))):
            sites = _sites(mol)
            if not sites:
                break
            new = _attach(mol, int(rng.choice(sites)), SUBSTITUENTS[rng.integers(len(SUBSTITUENTS))])
            if new is not None:
                mol = new
        smiles = Chem.MolToSmiles(mol)
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        key = Chem.MolToInchiKey(mol)[:14]
        if key and key not in found:
            found[key] = smiles
    return found


def _h(*values):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, values)).encode()).digest()[:8], 'big') / 2**64


def fragment_table(smiles):
    """Fragment neutral masses with structure-dependent base intensities and size."""
    mol = Chem.MolFromSmiles(smiles)
    total = Descriptors.ExactMolWt(mol)
    rows = []
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        pieces = Chem.GetMolFrags(Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=True),
                                  asMols=True, sanitizeFrags=False)
        for piece in pieces:
            mass = sum(a.GetMass() + a.GetTotalNumHs() * 1.00782503223
                       for a in piece.GetAtoms() if a.GetAtomicNum())
            if 30 < mass < total - 1:
                # Intensity depends on the cleaved bond environment: positional
                # isomers share fragment masses but differ in intensity pattern.
                env = (bond.GetBeginAtom().GetDegree(), bond.GetEndAtom().GetDegree(), bond.GetIdx())
                rows.append((mass, .05 + .95 * _h(smiles, env, round(mass, 3)), mass / total))
    for loss in (18.01056468403, 43.98982923914, 27.99491461957):  # H2O, CO2, CO
        if total - loss > 40:
            rows.append((total - loss, .3 * _h(smiles, loss), (total - loss) / total))
    rows.append((total, .4 + .6 * _h(smiles, 'precursor'), 1.))
    return total, rows


def simulate_spectrum(smiles, adduct, instrument, energy, rng, table):
    total, frags = table
    shift, mode, _ = ADDUCTS[adduct]
    charge = 2 if adduct == '[M+2H]2+' else 1
    precursor = (total + 2 * PROTON) / 2 if charge == 2 else total + shift
    ion = PROTON if mode == 'positive' else -PROTON
    sd = INSTRUMENTS[instrument] * 1e-6
    mzs, ints = [], []
    for mass, base, size in frags:
        if rng.random() < .2:
            continue
        # Higher energy shifts intensity toward small fragments.
        intensity = base * np.exp(-(size - (1.1 - energy / 80)) ** 2 / .18) * rng.lognormal(0, .25)
        mz = mass + ion
        mzs.append(mz * (1 + rng.normal(0, sd)))
        ints.append(intensity)
    for _ in range(int(rng.integers(0, 8))):
        mzs.append(rng.uniform(40, max(precursor, 60)))
        ints.append(rng.uniform(.005, .15))
    mzs, ints = np.asarray(mzs), np.asarray(ints)
    if len(ints) and ints.max() > 0:
        ints = ints / ints.max()
    order = np.argsort(mzs)
    error = rng.normal(0, INSTRUMENTS[instrument] / 2)
    return mzs[order].tolist(), ints[order].tolist(), precursor * (1 + error * 1e-6), error, mode


def _spectra_rows(key, smiles, count, source, rng, table):
    rows = []
    names = list(ADDUCTS)
    weights = np.asarray([ADDUCTS[a][2] for a in names])
    for _ in range(count):
        adduct = names[rng.choice(len(names), p=weights / weights.sum())]
        instrument = list(INSTRUMENTS)[rng.integers(len(INSTRUMENTS))]
        energy = float(rng.choice([10., 20., 30., 40., 60.]))
        mzs, ints, precursor, error, mode = simulate_spectrum(smiles, adduct, instrument, energy, rng, table)
        rows.append({'inchikey14': key, 'normalized_smiles': smiles, 'ingest_lib': source,
                     'molecular_formula': rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smiles)),
                     'ms2_mzs': mzs, 'ms2_normalized_intensities': ints, 'precursor_mz': precursor,
                     'adduct': adduct, 'ionization_mode': mode, 'instrument_type': instrument,
                     'collision_energy_ev': [energy], 'precursor_error_ppm': error})
    return rows


def generate(out, seed=7, molecules=3000, test_molecules=200, decoys=1500, duplicate_rate=.15):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    structures = list(generate_structures(molecules + test_molecules + decoys, rng).items())
    rng.shuffle(structures)
    library = structures[:molecules]
    test_novel = structures[molecules:molecules + test_molecules // 2]
    decoy = structures[molecules + test_molecules // 2:]
    tables = {}

    def table(smiles):
        if smiles not in tables:
            tables[smiles] = fragment_table(smiles)
        return tables[smiles]

    rows = []
    for i, (key, smiles) in enumerate(library):
        source = 'enveda-np-examples' if i % 12 == 0 else 'synth-lib-a' if i % 3 else 'synth-lib-b'
        new = _spectra_rows(key, smiles, int(rng.integers(1, 7)), source, rng, table(smiles))
        if source == 'enveda-np-examples':
            # NP molecules usually also have reference spectra elsewhere; some are
            # byte-identical copies, as when one library re-ingests another.
            extra = _spectra_rows(key, smiles, int(rng.integers(0, 4)), 'synth-lib-a', rng, table(smiles))
            copies = [dict(r, ingest_lib='synth-lib-b') for r in new if rng.random() < duplicate_rate * 3]
            new += extra + copies
        elif rng.random() < duplicate_rate:
            new.append(dict(new[0], ingest_lib='synth-lib-copy'))
        rows += new
    train = pd.DataFrame(rows)
    train.insert(0, 'spectrum_id', np.arange(len(train)))
    train.to_parquet(out / 'train.parquet', index=False)
    # Test: half known structures (fresh spectra), half novel structures.
    known_ids = rng.choice(len(library), test_molecules - len(test_novel), replace=False)
    test_rows, labels = [], []
    picks = [(library[i], 'known') for i in known_ids] + [(s, 'novel') for s in test_novel]
    for n, ((key, smiles), kind) in enumerate(picks):
        molecule_id = f'synth_{n:05d}'
        for r in _spectra_rows(key, smiles, int(rng.integers(1, 7)), 'test', rng, table(smiles)):
            test_rows.append({'molecule_id': molecule_id, **{k: v for k, v in r.items()
                              if k not in ('inchikey14', 'normalized_smiles', 'molecular_formula', 'ingest_lib')}})
        labels.append({'molecule_id': molecule_id, 'inchikey14': key, 'smiles': smiles, 'class': kind})
    pd.DataFrame(test_rows).to_parquet(out / 'test.parquet', index=False)
    pd.DataFrame(labels).to_parquet(out / 'test_labels.parquet', index=False)
    # COCONUT-shaped external structure DB: library, novel and decoy structures.
    db = [(s, Descriptors.ExactMolWt(Chem.MolFromSmiles(s)), Chem.MolToInchiKey(Chem.MolFromSmiles(s)))
          for _, s in library + test_novel + decoy]
    pd.DataFrame(db, columns=['canonical_smiles', 'exact_mass', 'inchikey']).to_parquet(
        out / 'coconut_structures.parquet', index=False)
    marker = {'synthetic': True, 'warning': 'Simulated data for pipeline validation; not real spectra.',
              'seed': seed, 'library_structures': len(library), 'train_spectra': len(train),
              'test_molecules': len(labels), 'novel_test_molecules': len(test_novel),
              'external_structures': len(db), 'duplicate_rate': duplicate_rate,
              'generator': 'casmi_exp/synthetic.py'}
    (out / 'SYNTHETIC.json').write_text(json.dumps(marker, indent=2) + '\n')
    return marker
