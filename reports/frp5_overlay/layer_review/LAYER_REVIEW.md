# FRP5 (public 0.495) post-layer review — cells 21/22, 24, 26, 35, 37, 38, 40 (cell 27 excluded)

Static review of the cells extracted from `analog.ipynb` (branch `claude/project-thread-me8ldr`). FRP5 is cells 6–38; cell 40 is the analog layer that was added later. Reproductions are in `repro.py` in this folder and run with the repository `.venv`. No Kaggle data was used; anything that needs the hidden test is reasoned from the code and says so.

## 0. Key context: cell 38 turns every "fail closed" into a failed run

Cell 38 runs in the scoring rerun (`KAGGLE_IS_COMPETITION_RERUN`) and asserts the following:

- l.18: every SMILES parses (`'Invalid submission SMILES'`).
- l.25: unique metric identities per list (tautomer-canonical InChIKey14 after stereo removal), and 1–25 candidates.
- l.40, 46–49: `_nnet_audit['status']=='applied'`, `_f3_audit['status']=='applied'`, `_p5_audit['status'].startswith('applied')`, no `exception` in the f3/p5 audits, `_p5_audit['rerun']['n_err']==0`, and that P5 reran all molecules.

If a layer keeps its input bytes ("failed closed: original bytes kept", "parent file kept after an error"), the next step is therefore an AssertionError in cell 38. The notebook then fails and the submission gets no score; it does not fall back gracefully to 0.490.

Calibration: the hidden test is fixed, and the 0.495 rerun passed cell 38. So data-driven triggers did not fire on the hidden test with exactly this code. Those are bad peak rows in the network, upstream identity duplicates and unparseable SMILES. What remains are (a) failures from timing and memory variance, and (b) any change upstream of cell 38 (new or edited layers, including the cell-27 overlay) that adds runtime, duplicates or invalid SMILES.

## Findings, ranked by likely impact

### F1 — High (robustness): budget, memory and session failures in cells 26 and 37 become fatal through cell 38
- Cell 26, `run()`, l.507–580. One 1800 s budget (`_NNET_CAP_S`) covers four steps:
  - building the test graph (O(n²) Python modified cosine);
  - loading the train library (about 2.5 M rows, two passes);
  - the library edges;
  - two reranks, plus the base rerank used for lock1.

  Any of the following leads to `status='failed closed…'` and then cell 38 l.46 fails:
  - TimeoutError;
  - the MemoryError guard (`_NNET_MIN_FREE_GB=2`);
  - `"submission changed concurrently"`;
  - the `backup.open("xb")` FileExistsError.

  The library arm (A) has no fallback to the plain arm: a library-stage error discards the whole layer.
- Cell 37: `_P5_BUDGET_S=5400` and the session guard `_p5_allow<600` raise TimeoutError ("p5tail: session-time guard"). Cell 38 l.40/48 fails on that.
  - The guard measures from `NB_T0`, so every second added upstream (e.g. a slower cell-27 overlay) moves P5 toward this guard.
- Data-triggered variant (demonstrated in R4, `repro.py`): `build_spectra` raises `ValueError('invalid peak values')` when a single row has a NaN or negative intensity, or mismatched peak arrays. That disables the network for all molecules. This did not happen on the hidden test (see section 0).
- Fix: in cell 38, turn the layer-status asserts (l.40, 42, 46–49) into logged warnings, and keep the format/identity asserts (l.12–25).
  - This is provably non-negative relative to an errored submission: a valid file scores ≥ 0, while an error has no score.
  - It changes nothing when every layer applies, so the 0.495 output stays byte-identical.

### F2 — Medium, latent: cell 22 can write lists that cell 38 rejects
- Steps 1–2 (l.205–224) keep strings with `k == ''` (unparseable), because the test is `if not k or k not in seen_k`. Cell 38 l.18 then fails with "Invalid submission SMILES".
- Step 3 fallback (l.254–261) appends only strings that steps 1–2 skipped. Since steps 1–2 already added every new-identity string from prim/CUSTOM/V2, those skipped strings are exactly the identity duplicates.
  - Reproduction R2: `['CCO','CCN']` + CUSTOM `'CCO;CCN;OCC'` → `['CCO','CCN','OCC']`, where CCO and OCC are both LFQSCWFLJHTTHZ. That trips cell 38 l.25.
- Cell 22's own asserts (l.278–279) check string uniqueness only, so they do not catch either case.
- This did not fire in the 0.495 rerun: upstream lists are identity-deduplicated by the frozen `safe_extend` and consensus.
- Fix: drop step 3 and skip `k == ''`. Duplicates and unparseable strings can never score, so the change is MRR-neutral, and it removes a fatal path.
- **Round 4 correction:** "MRR-neutral" holds at cell 22's output only. FR 3-25 and the neighbour network z-score within each list, so removing entries can reorder later layers; end to end it is a conditional claim. Status: reproduced on the real cell source, opt-in fix `PXM_F2_FILTER` in `kaggle_frp5/cell_patches.py` (filter after all fills, no refill), variant `cell22fix_resilient`.

### F3 — Low, missed signal: the mass prior ignores the water-loss adducts in the competition's vocabulary
- Cell 21 `_ADD` (l.10–11) has 7 adducts. `[M-H2O+H]+`, `[M-2H2O+H]+` and `[M-H2O-H]-` map to NaN; they are present in `baseline.ADDUCT_MASS` (R1).
- Molecules whose spectra are all water-loss adducts get no `MASS_PEN`, no `MASS_PPM` and no rank-1 mass rule (cell 24 l.40).
- The other values match the repo constants to within 3e-6 Da. NaN is filtered (`np.isfinite`), so there is no silent zero mass. This is a missed opportunity, not a harmful defect.
- Extending the table is not provably positive: the rank-1 rule moves leaders, so it needs a board or panel test.
- **Round 4 status:** reproduced on the real cell source (water-loss-only molecule absent from `MASS_PPM`). Opt-in switch `MASS_WATER_ADDUCTS` exists but is **excluded from every variant**; `kaggle_frp5/adduct_mass_calibration.py` measures on train whether the cell-21 ppm band fits these adducts (not run here).

### F4 — Low: the cell-22 LOTUS index uses only the first spectrum's `nm`
- `drop_duplicates('molecule_id')` (l.164) keeps the first row. If that row's `nm` is NaN (adduct unknown to the base `ADDUCTS`), the molecule gets no LOTUS backfill even when other spectra have a valid `nm` (R6).
- Fix: use the median of the finite `nm` values. LOTUS fills only vacant tail slots and is identity-checked, so the fix is provably non-negative for MRR and cannot create a cell-38 duplicate.
- **Round 4 correction:** non-negative at cell 22's output only (new entries go after existing ones); downstream FR/network rescoring can lift an added candidate above the truth, so end to end it is conditional. Implemented as the first *finite* `nm` (keeps the original's first-row rule where it is finite) behind `PXM_F4_FIRST_FINITE_NM`, variant `cell22fix_resilient`.

### F5 — Info / design risk, not proven harmful
- Cell 26 lock1 keeps the plain N-1c leader, not the input leader. `rerank_lists` can move rank 1 (`base_top1_changed`); `lock_rank1` locks relative to `base_output`. This is consistent with the cell-0 text ("step-4 leader kept"), so it is not a broken claim.
- Cell 26 `rerank_lists` z-scores the neighbour evidence per list, which makes it scale-free: evidence of 1e-6 on rank 25 of a 25-list moves that candidate to rank 6 (R3). Weak edges can therefore move candidates as much as strong ones. Changing this is not provably safe without data.
- Cell 26 uses only `[M+H]+`/`[M-H]-` spectra. The analog layer (cell 40) skips `[M-2H2O+H]+`. Both skip silently and keep the input order. Again, no zero-mass path.

## Checked and found correct
- Neutral-mass constants:
  - cell 21: Na, K, NH4, H, −H, formate, Cl;
  - cell 40 `ADDUCT`: electron-corrected, incl. `[M+CH2O2-H]-` = +44.998203.
- Unknown and multi-charge adducts become NaN or are skipped in cells 21, 26, 35 and 40. No layer uses a centre mass of 0.
- Cell 22 leader rule: the `p[0] != v[0]` string comparison is safe, because Spectral Parallax (cell 15 `_post.decision`) only permutes V2 strings.
- Cell 22's `_to_k14` / `_IDMAP` (metric_key = frozen `metric_identity`[0] = `canonicalize_smiles_to_ik14`) uses the same algorithm as cell 38.
- Rank locks:
  - FR 3-25: ranks 1–2 asserted;
  - P5: ranks 1–2 asserted, inserted identities unique;
  - analog: rank 1 asserted, permutation only;
  - mass rule: permutation only.
- Lengths: every layer keeps 1–25 candidates. P5 cuts at 25; cell 22 truncates.
- Order stability: all sorts are stable (Python `sort`, `kind='stable'`, or `lexsort` with an index tie-break). No order instability found.
- File writes: every layer writes a temp file and then `os.replace`, and restores the parent bytes on error.
  - Cell 40 checks for concurrent changes.
  - Cell 40 runs after cell 38, so its output is not covered by the cell-38 identity check. It is permutation-only, so this is fine.

## Note for the cell-27 owner
Cell 27 checks `match_smi in smis` by string only. Prepending a structure that is already in the list under a different SMILES string creates a metric-identity duplicate, which per F1/F2 is fatal at cell 38 l.25. Any overlay change should therefore:
- deduplicate by tautomer-canonical InChIKey14;
- check that `match_smi` parses;
- add little runtime, because P5's session guard follows cell 27.
