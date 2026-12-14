# SYNTHETIC smoke of the real-data audit (not real results)

- git commit: 614ba578f19eed9c2c404dbeaecc89c87befabc0 (dirty: False)
- inputs: {'train': 'data_synthetic/train.parquet', 'test': 'data_synthetic/test.parquet', 'external': 'data_synthetic/coconut_structures.parquet'}

## Offline audit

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

## Offline validation (train.parquet only)

- known-legacy_consensus: MRR@25 0.7808 CI95 [0.7347, 0.8249], top1 0.695, n=200, queries ac925411cbcb
- known-legacy_hybrid: MRR@25 0.7947 CI95 [0.7502, 0.8345], top1 0.695, n=200, queries ac925411cbcb
- known-legacy_hybrid-deterministic: MRR@25 0.7937 CI95 [0.7485, 0.8341], top1 0.695, n=200, queries ac925411cbcb
- unknown-legacy_hybrid: MRR@25 0.2574 CI95 [0.2372, 0.2773], top1 0.000, n=200, queries 985513add322
- unknown-legacy_hybrid-deterministic: MRR@25 0.2577 CI95 [0.2376, 0.2776], top1 0.000, n=200, queries 985513add322
- np-copies_removed-legacy_consensus: MRR@25 0.6066 CI95 [0.5457, 0.6676], top1 0.525, n=200, queries 04072d09af0d
- np-copies_kept-legacy_consensus: MRR@25 0.9175 CI95 [0.8799, 0.9510], top1 0.895, n=200, queries 04072d09af0d
- known-holdout-legacy_hybrid-for-neural0: MRR@25 0.7843 CI95 [0.7397, 0.8219], top1 0.665, n=200, queries 1e1e0d555c19
- known-holdout-neural0: MRR@25 0.7745 CI95 [0.7271, 0.8132], top1 0.670, n=200, queries 1e1e0d555c19
- unknown-holdout-legacy_hybrid-for-neural0: MRR@25 0.2736 CI95 [0.2538, 0.2948], top1 0.000, n=200, queries 75f3f8b696b4
- unknown-holdout-neural0: MRR@25 0.3412 CI95 [0.3028, 0.3826], top1 0.130, n=200, queries 75f3f8b696b4
- determinism_known: {"molecules": 200, "full_list_changed": 15, "top1_changed": 0, "candidate_set_changed": 6, "mrr_difference_deterministic_minus_default": {"molecules": 200, "difference": -0.0009343434343434344, "ci95": [-0.002702020202020202, 0.0]}}
- determinism_unknown: {"molecules": 200, "full_list_changed": 23, "top1_changed": 2, "candidate_set_changed": 11, "mrr_difference_deterministic_minus_default": {"molecules": 200, "difference": 0.00024999999999999995, "ci95": [0.0, 0.0007499999999999998]}}
- np_copy_leak_kept_minus_removed: {"molecules": 200, "difference": 0.3109583333333334, "ci95": [0.25524791666666663, 0.3676166666666665]}
