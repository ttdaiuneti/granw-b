# GranW-B: class-balanced fuzzy-rough reduction and classification for imbalanced, incomplete data

Code and fold-level results for the paper *Aligning Attribute Reduction with Class-Balanced
Fuzzy-Rough Classification for Imbalanced, Incomplete Data*.

GranW is a class-weighted granule classifier on the conservative-overlap similarity R_CO, which needs
no imputed value. GranW-B selects attributes with the criterion gamma^w, computed from the
leave-one-out class masses of GranW, by the tolerant backward search, and then classifies with GranW
on the selected reduct.

> **MAR results.** The MAR results reported in the paper use average ranks for tied values. They are
> the files in `extension/e1h/`, produced through the patched MAR loader of `extension/mar_avg.py`;
> `e2b_tables.py` and `audit_tables.py` read them automatically. The row-order MAR files in
> `extension/e1_out/` are kept for comparison only. See [MAR with average ranks](#mar-with-average-ranks).

## Layout

| Path | Content |
|------|---------|
| `cofrs_code/` | R_CO, the soft dependency degree and the UCI loaders, copied unchanged from [cofrs](https://github.com/ttdaiuneti/cofrs) at commit `30ccc3f`. |
| `*.py` (top level) | Library modules: reduct search and delta tuning, granule classifier, IFROWANN, polar encoding, extra loaders, and `pp2_raw_results.py`, a separate unoptimised implementation used as a reference. |
| `extension/e1_core.py` | Fast implementation of R_CO, GranW, gamma^w and the search used by every experiment. |
| `extension/*_out/`, `extension/e1h/` | Fold-level results: one CSV per condition, one row per (seed, fold, method). |
| `extension/E1*_LOCK.sha256` | SHA-256 checksums of the stored results and of the scripts that produced them. |
| `extension/data_cache/` | The six benchmarks of groups C and D with injected missing values (seed 2026), the six imbalanced-learn source files (`imblearn/zenodo/`) and the OpenML files of Sick (38) and Anneal (2). |
| `extension/e1q/cache/` | The same benchmarks injected with the seeds 2027 and 2028 (see [Three versions of the injected missingness](#three-versions-of-the-injected-missingness)). |
| `extension/tests/` | Assertion tests of the OEFRSI and SMOTE-NDERR reimplementations against hand-computed examples, and a mutation check. |
| `uci_cache/`, `netcache.py` | Local copies of the UCI files read by the loaders, named by the SHA-1 of their URL. |
| `dataset_cache/` | The UCI Mushroom file, from which a fixed subsample of 1000 objects is drawn. |
| `generated/` | Output of the table and figure scripts. |
| `manuscript_ai` | Symbolic link to `generated/`: `e1s_tables.py` and `e1s_posthoc.py` are locked and write to this name. |

`extension/e1_config.md`, `extension/e1g_config.md` and `extension/e1k_config.md` to `extension/e1s_config.md`
are the protocol notes written before the runs (in Vietnamese).

## Requirements

Python 3.9.6 with numpy 2.0.2, pandas 2.3.3, scipy 1.13.1, scikit-learn 1.6.1, imbalanced-learn 0.12.4
and matplotlib 3.9.4 (`pip install -r requirements.txt`). Every dataset is included, so no download
is needed: `netcache.py` redirects the loaders' UCI URLs to `uci_cache/`. Setting `GRANWB_OFFLINE=1`
makes a missing local copy an error instead of a download.

## Reproducing the tables, figures and numbers

```bash
cd extension
python3 e1g_tables.py      # sensitivity table and figure
python3 e2b_tables.py      # every other table and generated/numbers.tex
python3 e2b_figs.py        # remaining figures
python3 e1jk_tables.py     # comparison with the published reducers OEFRSI and SMOTE-NDERR
python3 e1l_tables.py      # OEFRSI under other readings of its source, and the scaling checks
python3 e1q_tables.py      # groups C and D pooled over three versions of the injected missingness
python3 e1r_tables.py      # leave-one-out with scales re-estimated without the held-out object
python3 e1s_tables.py      # empty granules and the bound with the fallback (Table of bounds per dataset)
python3 e1s_posthoc.py     # post hoc correlations of the bound gap with the empty-granule rate
python3 audit_tables.py    # recomputes every table cell independently from the raw results
python3 audit_jk.py        # recomputes every in-text number independently from the raw results
(cd tests && python3 test_oefrsi.py && python3 test_nder.py)
python3 example_prelim.py  # Examples 1 and 2 and the non-monotonicity construction, in exact fractions
```

## Checking the stored results

```bash
cd extension
for f in E1*_LOCK.sha256; do grep -v '^#' "$f" | shasum -a 256 -c; done
```

## Re-running the experiments

All runs use 5x5 stratified cross-validation (seeds 42-46). Every runner appends one (seed, fold)
block at a time and skips blocks that are already stored, so it can be interrupted and resumed.

| Script | Output | Content |
|--------|--------|---------|
| `e1_run.py` | `e1_out/` | The six COFRS pipelines (Gran-unw, GranW, Gran-unw-B, GranW-B and two variants of GranW-B), size-matched controls and the default-parameter baselines. |
| `e1b_run.py`, `e1b_par_blocks.py`, `e1b_ifrowann_d.py` | `e1b_out/`, `e1b_out_full/` | Tuned external methods, GranW at GranW-B's threshold, fallback statistics, and the COFRS pipelines on group D. |
| `e1c_run.py`, `e1c_stats.py` | `e1c_out/` | Tuned external methods on GranW-B's reduct. |
| `e1d_lenz.py` | `e1d_out/` | The classifier of Lenz et al. (2021). |
| `e1e_run.py` | `e1e_out/` | The search on the exact balanced leave-one-out error. |
| `e1f_harness_infold.py` | `e1f_harness_infold.csv` | 3-NN and RBF-SVM with default parameters on the selected reducts. |
| `e1g_sens.py` | `e1g_out/` | Sensitivity to delta, epsilon, tau, m0 and k0. |
| `e1_ties.py` | `e1_ties.csv` | Tie handling of the fallback neighbourhood under random row orders. |
| `e1_shared_check.py` | `e1_shared_check.csv` | External methods on GranW's reduct. |
| `e1_gate_reproduce.py` | (prints) | Agreement of `e1_core.py` with the separate implementation (`raw_results.csv`). |
| `e1h_run_all.py`, `mar_avg.py` | `e1h/` | Group C under MAR (see below). |
| `e1i_float64_check.py` | `e1i_float64_check.csv` | The searches of GranW and GranW-B rerun with every s_a stored in double precision. |
| `e1j_run.py`, `e1j_reducers.py` | `e1j_out/` | GranW with the reducts of OEFRSI (Pan et al., 2026) and SMOTE-NDERR (Zhang et al., 2018). |
| `e1k_joint.py` | `e1k_out/` | GranW-B with the four fixed constants changed together. |
| `e1l_run.py`, `e1l_oefrsi_variants.py` | `e1l_out/` | OEFRSI under the readings that change one point its source leaves open. |
| `e1o_run.py` | `e1o_out/` | OEFRSI with base-2 logarithms, permuted row orders and permuted nominal codes. |
| `e1p_run.py`, `e1p_shared.py` | `e1p_out/` | Every external method rerun with scaling fitted on the training fold only (see below). |
| `e1q_run.py`, `e1q_inject.py` | `e1q_out/` | Groups C and D on the versions injected with the seeds 2027 and 2028. |
| `e1m_peak_mem.py`, `e1n_polar_foldwise.py` | `e1m_peak_mem.log`, `e1n_polar_foldwise.csv` | Peak memory of one outer fold; polar encoding scaled on the training fold. |
| `e1r_run.py` | `e1r_out/` | gamma^w, the bound and the reduct with every sigma_a re-estimated without the held-out object. |
| `e1s_run.py`, `e1s_fbsize.py` | `e1s_out/`, `e1s_cand/`, `e1s_fbsize.csv` | Empty granules, gamma^w with the fallback masses and its bound; fallback neighbourhood sizes. |
| `r020_const_cols.py`, `r020_const_rerun.py`, `r020_global_check.py` | `r020_global_*.csv` | Effect of the global min-max of `e1_run._prep` on the internal pipelines (no change in G-mean or worst-class recall). |

### MAR with average ranks

Under MAR a cell of row i is removed with probability 0.4 r_i, where r_i is the rank of row i on the
first attribute divided by the number of rows. The paper uses average ranks for tied values, so rows
with the same value have the same removal probability. `e1_data.inject` breaks ties by row order;
`mar_avg.py` replaces that loader at run time, and the MAR results of the paper are those in `e1h/`
(injected data in `e1h/cache/`). `e2b_tables.py` and `audit_tables.py` read the MAR rows from `e1h/`.
The row-order results in `e1_out/` and the comparison in `e1h_out/` and `e1h/numbers_mar_check.tex`
are kept for reference.

### Fold-wise scaling of the external methods

`e1_run._prep` scales every continuous attribute by its min and max over the whole table. The COFRS
pipelines are unaffected, since R_CO with sigma_a computed on the training fold is invariant under affine maps
(`r020_global_check.py`). The external methods were rerun without this step (`e1p_out/`), so that each
scales on its own training rows only; `foldwise_override.py` puts these values in place of the stored
external-method rows when the tables are built.

### Three versions of the injected missingness

Groups C and D were injected three times, with the seeds 2026 (`data_cache/`, results in `e1_out/`,
`e1b_out/`, `e1d_out/`, `e1h/`) and 2027 and 2028 (`e1q/cache/`, results in `e1q_out/r2027/` and
`e1q_out/r2028/`). The injection probabilities are the same; only the seed changes. `e1q_tables.py`
pools the average ranks over the three versions and lists the ranks of each version.

## Licence

MIT (see `LICENSE`). The datasets are those of the UCI Machine Learning Repository, OpenML and
imbalanced-learn, under their own terms.
