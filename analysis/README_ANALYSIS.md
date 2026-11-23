# Analysis — derived quantities, diagnostics, and figures

The `analysis/` package turns a sampling posterior into the paper's derived
quantities and figures. It is pure post-processing of the `.pt` written by
`run_sampling.py`: it reuses the Heun integrator, the TOV stable-branch logic and
the weighted-quantile utility from `eos_sampling.reweighting`, and adds
pressure / energy-density reconstruction, the conformality diagnostics
(\(\gamma, \Delta, d_c\)), fiducial NS quantities, a phase-transition flag, the
symmetry-energy slope \(L\), the comparison of the priors before the data, the
shape statistics behind the origin of the \(c_s^2\) peak, literature comparisons,
and the publication figures.
No new sampling, TOV solving or pQCD evaluation happens here.

`notebook_diagnostics_kde.ipynb` is the driver; the `.py` modules are the library
it calls (all re-exported from the package root).

## Layout

| Path | Role |
|------|------|
| `notebook_diagnostics_kde.ipynb` | Driver — loads the posterior, calls everything, writes the figures. Start here. |
| `diagnostics.py` | Derived quantities: \(P\), \(\varepsilon\), \(\gamma\), \(\Delta\), \(d_c\), fiducial NS quantities, phase-transition flag and its Bayes factor, \(L\), shape statistics of the \(c_s^2\) profiles. |
| `plots.py` | Figure primitives (diagnostics panel, \(M\)–\(R\) band with NICER markers, legends, training curves). |
| `comparisons.py` | Loads the Annala et al. 2023 GP and C4 ensembles and reduces them to overlay bands; loads the GP draws with their pQCD scores and the training library. |
| `nature_figures.py` | Assembles the combined publication figures from those primitives. |
| `chEFT/` | χEFT anchor extraction — see `README_EXTERNAL_DATA.md` §1–2. |
| `res_comparison/` | Training logs of the augmented-family models. |
| `training/` | Training library, `class1.npy` … `class10.npy`. |
| `../posteriors/`, `../priors/` | Posteriors and priors in the repository root, from the Zenodo record of this work (`README_EXTERNAL_DATA.md` §6) or the scripts of `README_SAMPLING.md`. |

## Input

Everything keys off the dict written by `run_sampling.py` (loaded via
`torch.load`): `samples_phys` (per-sample \(c_s^2(n_B)\)), `nB_grid`, the
`reweighting` block (importance `weights`, cached TOV `M`/`R`/`Lambda`, ESS),
`ref_point` (`eps_ref`, `P_ref` from the χEFT anchor) and `cs2_cov`/`cs2_sigma`.
The shipped notebook uses `../posteriors/posterior_baseline.pt`; set
`OUTPUT_PATH` to another file of `../posteriors/` or to your own.

## Quick start

Before the first run, from the `analysis/` folder, check that

1. the Zenodo record of this work is unpacked into the repository root, giving
   `../posteriors/` and `../priors/` (`README_EXTERNAL_DATA.md` §6), or that
   these files were made with the scripts of `README_SAMPLING.md`;
2. the Annala ensembles are in `../external/annala2023_GP/` and
   `../external/annala2023_C4/C4/` (`README_EXTERNAL_DATA.md` §5);
3. the GP pQCD scores are in `../priors/` (run `python apply_pqcd_annala_gp.py`
   from the repository root; they are not in the Zenodo record);
4. the χEFT `.npy` are in `chEFT/` (`README_EXTERNAL_DATA.md` §2);
5. the training library and the training logs are in place (table below).

Then open the notebook and run it top to bottom. Figures are written to
`plots/`. Its 17 sections mirror the module API: the priors before the data
(§4.1), \(P,\varepsilon\) and the conformality trio, the phase-transition
posterior, the origin of the \(c_s^2\) peak (§7.1), fiducial NS quantities, the
Annala GP/C4 comparisons, the combined Nature figures, the fiducials table and
forest plot, and numbers that combine several sections (§17). The shipped
notebook runs on `posterior_baseline.pt`. For another posterior set
`OUTPUT_PATH` (§2) and run again; the cells of §7.1 need the posterior with pQCD
at \(8\,n_0\) built from the loaded one (`../posteriors/posterior_pqcd_at_8n0.pt`
is built from the baseline) and are skipped otherwise.

## Modules

- **`diagnostics.py`** — `compute_P_eps_ensemble` (Heun integration to \(P,
  \varepsilon\)), `compute_diagnostics` (\(\gamma, \Delta, d_c\)),
  `fiducial_NS_quantities`, `phase_transition_diagnostic`, and two
  symmetry-energy-slope estimators (`compute_L_per_sample_textmethod`,
  `compute_L_from_S2_samples`) with their
  BUQEYE SNM baselines. Reads the χEFT `.npy` (default `chEFT/`, `Lambda=500`);
  writes nothing. Also the Bayes factor of the transition signature with its
  bootstrap interval (`bf_with_ci`) and the shape statistics of the profiles:
  decline inside the star and above \(n_\mathrm{TOV}\) (`window_stats`, `beyond`),
  the same-height test (`same_height`, `boot`), the continuation above
  \(n_\mathrm{TOV}\) (`continuation`, `mechanism`), jumps between grid points
  (`step_features`) and the onset density of the signature (`onset_events`,
  `bf_shape`).
- **`plots.py`** — the visualization layer: `plot_M_R_band` (numbered NICER
  markers), the single diagnostic panel used by `nature_figures.py`, the legend
  helpers, `plot_training_curves` and `plot_training_curves_all`. Functions
  return `(fig, axes)` and save only to a caller-supplied path.
- **`comparisons.py`** — `load_annala_ensemble` (GP pickle) and
  `load_annala_interpolation_ensemble` (C4 directory of `.npy`), plus
  `compute_external_band` / `compute_external_M_R_band` to turn either into overlay
  bands. The C4 reconstruction needs an \(\varepsilon, P\) anchor at ~1 \(n_0\),
  printed by `chEFT/extract_anchor_1n0.py` (paste into the notebook's `C4_ANCHOR`).
  `load_gp` returns the GP draws with \(n_\mathrm{TOV} \le 8\,n_0\) on our grid and
  on their own, with the likelihoods for each placement of pQCD
  (`apply_pqcd_annala_gp.py`); `load_training` returns the thinned training
  library and its χEFT-compatible profiles.
- **`nature_figures.py`** — `figure_prior_overview`, `figure_peak_origin`,
  `figure_diag_mr_2x2`, `figure_fiducials_forest`, `figure_continuation`,
  `figure_gamma_dc_si`: a library (no `__main__`) that arranges the primitives
  into the paper's multi-panel figures.

## Annala inputs

What the notebook reads (the paths are set in its configuration cell):

- **GP** (`../external/annala2023_GP/EoS_ensemble.pickle`, Zenodo 10101447) — a
  pickled `(df, n)`; from `df` the code takes the columns `cs2`, `e`, `p`, `mu`
  (GeV units), the published weight columns `X_rays`, `r_J0348`, `QCD_10ns`,
  `TD_BH`, the TOV arrays `m`, `r`, `L`, and `mmax` and `TOV_index`.
- **C4** (`../external/annala2023_C4/C4/`, the `C4` folder of `appendix.zip`,
  Zenodo 10102436) — `cs2.npy` and `n_long_grid.npy` (required by the loader),
  `radius_MASS.npy` and `mass_grid.npy` (the \(M\)–\(R\) band of the notebook),
  `gamma.npy` and `dc.npy` (used when present, otherwise recomputed); uniform
  weights.

## External inputs

| Input | For | Source |
|-------|-----|--------|
| posterior `.pt` in `../posteriors/` | everything | Zenodo record (`README_EXTERNAL_DATA.md` §6), or `README_SAMPLING.md` |
| `../external/annala2023_GP/EoS_ensemble.pickle` | Annala GP overlay, GP prior | Zenodo 10101447 (`README_EXTERNAL_DATA.md` §5) |
| `../external/annala2023_C4/C4/` `.npy` | Annala C4 overlay | Zenodo 10102436 (`README_EXTERNAL_DATA.md` §5) |
| `chEFT/` `.npy` | SNM baseline and \(L\) | regenerate with `chEFT/cs2_betaeq_anchors.py` (§2) |
| `../posteriors/posterior_pqcd_at_8n0.pt` | placement of pQCD (§7.1) | `apply_pqcd_termination.py` (in the Zenodo record) |
| `../priors/gp_pqcd_scores.npz`, `gp_pqcd_scores_shifted.npz` | GP prior with pQCD (§4.1, §7, §7.1, §12) | `apply_pqcd_annala_gp.py` (not in the Zenodo record) |
| `../priors/unconditional_samples.npz` | unconditional draws (§4.1) | `run_sampling_unconditional.py` (in the Zenodo record) |
| `res_comparison/training_log_class11.csv`, `…12.csv`, `…13.csv` | training curves of the augmented-family models (§1) | `run_training.py` |
| `training/class1.npy` … `class10.npy` | training library (§4.1) | `eos_training_curves/` |

## Outputs

Figures under `plots/`: `training_curves.png`, `training_curves_all.png`,
`Fig_prior_overview.pdf`, `Fig_peak_origin.pdf`, `Fig_continuation.pdf`,
`fig_diag_structure_nature.png`, `fig_gamma_dc_SI.png`,
`fiducials_forest_nature.png`. The master fiducials table (§15) is shown inline in
the notebook, not saved.

## Dependencies

`numpy`, `scipy`, `torch`, `matplotlib` (the notebook also uses `pandas` and
`IPython`); internally `eos_sampling.reweighting`.
