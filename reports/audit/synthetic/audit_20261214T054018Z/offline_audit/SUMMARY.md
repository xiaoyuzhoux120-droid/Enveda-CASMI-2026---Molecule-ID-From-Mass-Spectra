# CASMI offline audit summary

- synthetic marker: YES - synthetic data
- rows: train 23,188, test 1,344
- malformed rows: train {'rows': 23188}, test {'rows': 1344}
- duplicate train spectra: 1,606; in >1 source: 1,606; conflicting labels: 0
- NP spectra copied elsewhere: 742 of 1,701 (407 molecules)
- test molecules with an identical train spectrum: 0
- adduct spectra not in legacy table: train 1,582, test 86; unparseable even with extended parser: train 0, test 0
- test molecule groups: {'mass_candidates_in_train': 368, 'no_train_structure_in_window': 24, 'no_center_legacy_adducts': 8}
- test center status: {'legacy': {'ok': 322, 'partial': 70, 'unparseable': 8}, 'extended': {'ok': 400}}
- train/NP groups: {'train_molecules': 6000, 'molecules_with_1_spectrum': 772, 'molecules_with_2plus_spectra (known-protocol eligible)': 5228, 'enveda-np-examples_molecules': 500, 'enveda-np-examples_known_via_other_sources': 480, 'enveda-np-examples_known_after_removing_identical_copies': 370, 'enveda-np-examples_only_unknown_proxy': 20}
- structure keys: {"status": "ok", "rdkit": "2026.09.3", "train_pairs": 6000, "train_smiles_with_multiple_keys": 0, "train_keys_with_multiple_smiles": 0, "train_bad_key_format": 0, "train_checked": 6000, "train_unparseable_smiles": 0, "train_key_mismatch": 0, "external_checked": 9400, "external_unparseable_smiles": 0, "external_key_mismatch": 0, "note": "Local scoring compares the first InChIKey block of predicted SMILES with the label; mismatches mean key-based and SMILES-based scoring disagree."}
- legacy record order: ties 536, default argsort e76ef188b23e8997, stable c45de2801f627983
- external order: default argsort b7061523f17c2c12
- numpy 2.5.5, python 3.12.3, x86_64
- seconds: 20.6
