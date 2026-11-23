# Sampling — posterior generation and reweighting

The sampling stage draws equation-of-state samples from the trained diffusion
prior and conditions them on astrophysical + pQCD data by **post-hoc importance
reweighting**. Three scripts, run in sequence; only the first draws samples and
solves TOV — the other two are seconds of NumPy on cached arrays. Four further
scripts make the inputs of the comparisons in the paper (see *Comparison runs*).

| Script | Does | Draws / TOV? |
|--------|------|--------------|
| `run_sampling.py` | Draws \(N\) samples from the DDPM prior (χEFT anchors inpainted), TOV-solves each, and applies the **summary-mode** NICER + GW + \(M_\mathrm{max}\) + pQCD reweighting. Writes a `.pt`. | yes |
| `apply_kde_nicer.py` | Re-reweights a saved `.pt`, upgrading the NICER term to the **tier-2 KDE** likelihood (J0740 Salmi + J0437 Choudhury *or* Miller; J0030 stays summary). Reuses cached `M`/`R`/`Lambda` and the GW/\(M_\mathrm{max}\)/pQCD log-L. | no |
| `apply_heavy_mass_constraint.py` | Multiplies the existing weights by a one-sided heavy-mass (\(M_\mathrm{TOV}\) floor) likelihood on the cached \(M_\mathrm{max}\) (default PSR J0952−0607, \(2.35\pm0.17\,M_\odot\)). | no |

Flow: `run_sampling.py` → summary `.pt` (`priors/eos_EFT_posterior_L500.pt`) →
`apply_kde_nicer.py` → KDE `.pt` (`posteriors/posterior_baseline.pt`) →
*(optional)* `apply_heavy_mass_constraint.py` → `+J0952` `.pt` (`posteriors/posterior_plus_J0952.pt`). Each script has an
input/output path at the top of its config block; point the analysis notebook's
`OUTPUT_PATH` at whichever `.pt` you want to inspect.

## Where each variation is set

- **Sample count** — `n_samples` in `run_sampling.py` (100 000 in every run below).
- **χEFT cutoff Λ** — `LAMBDA` in `run_sampling.py` (500 or 450); selects the
  `cs2_BETAEQ_Lambda-<Λ>_*` anchors from `analysis/chEFT/`. `run_sampling.py`
  then writes `priors/eos_EFT_posterior_L450.pt`; set `OLD_PT` in `apply_kde_nicer.py`
  to it.
- **Prior / model** — `checkpoint_path` in `run_sampling.py`:
  `checkpoints/eos_ddpm_best_base_line.pt` for the baseline,
  `eos_ddpm_best_11.pt`, `eos_ddpm_best_12.pt`, `eos_ddpm_best_13.pt` for the
  "+class" robustness runs, which use a model retrained with one extra validation class added
  (class 11 = `gp_cs2`, 12 = `pwlinear_cs2`, 13 = `metamodel`, from
  `eos_class_validation_curves/`).
- **Causality filter** — `cs2_tolerance` / `cs2_floor` in `run_sampling.py`
  (0.015 / 10⁻³). A draw is kept if \(-0.015 \le c_s^2 \le 1.015\) at every grid
  point; a kept draw with values outside \([0,1]\) is clipped to \([10^{-3},1]\),
  all others stay as drawn. The tolerance is five times the measured noise of
  the network on a Maxwell plateau (0.003). `cs2_tolerance = 0` gives the strict
  filter; the output stores `cs2_clipped`, which marks the clipped draws.
- **J0437 NICER analysis** — `J0437_ANALYSIS` in `apply_kde_nicer.py`
  (`"choudhury"` or `"miller"`; `"summary"` reproduces the tier-1 term).
- **Heavy mass** — `M_LOW` / `SIGMA` / `ONE_SIDED` in
  `apply_heavy_mass_constraint.py` (default J0952, one-sided floor).

The baseline always carries the GW170817 tidal term and an \(M_\mathrm{max}\)
floor at \(1.908\,M_\odot\) (J1614−2230); run 2 adds J0952 on top of that.

## Production runs

Every run does summary reweighting first (`run_sampling.py`), then the KDE
(`apply_kde_nicer.py`, Choudhury unless noted).

| # | Model · N | Λ | KDE | Extra step | Purpose | Posterior file |
|---|-----------|---|-----------|------------|---------|----------------|
| 1 | baseline · 100 000 | 500 | Choudhury | — | **final result** | `posterior_baseline.pt` |
| 2 | baseline · 100 000 | 500 | Choudhury | `apply_heavy_mass_constraint.py` on run 1 (+J0952) | effect of a heavy-mass constraint | `posterior_plus_J0952.pt` |
| 3 | baseline · 100 000 | 500 | **Miller** | — | effect of Miller's larger error bars | `posterior_J0437_miller.pt` |
| 4 | baseline · 100 000 | **450** | Choudhury | — | robustness — χEFT cutoff | `posterior_cutoff_450MeV.pt` |
| 5 | baseline **+ class 11** · 100 000 | 500 | Choudhury | — | robustness — prior (+`gp_cs2`) | `posterior_library_MI_class11.pt` |
| 6 | baseline **+ class 12** · 100 000 | 500 | Choudhury | — | robustness — prior (+`pwlinear_cs2`) | `posterior_library_MII_class12.pt` |
| 7 | baseline **+ class 13** · 100 000 | 500 | Choudhury | — | robustness — prior (+`metamodel`) | `posterior_library_MIII_class13.pt` |

Run 1 is the headline posterior; run 2 reweights it; run 3 swaps only the J0437
likelihood; runs 4–7 are independent 100 000-sample re-runs that vary one
ingredient each. `apply_kde_nicer.py` writes `posteriors/posterior_baseline.pt`
(`posteriors/posterior_J0437_miller.pt` for run 3); for runs 4–7 its output is
renamed to the file in the last column. All seven files are in `posteriors/` of
the Zenodo record of this work (`README_EXTERNAL_DATA.md` §6).

## Inputs & outputs

`run_sampling.py` needs the trained checkpoint (`checkpoints/eos_ddpm_best_base_line.pt`, or
`checkpoints/eos_ddpm_best.pt` written by your own `run_training.py`),
the χEFT anchors in `analysis/chEFT/` (`README_EXTERNAL_DATA.md` §1–2) and the
pQCD data (`README_EXTERNAL_DATA.md` §3). The KDE step (`apply_kde_nicer.py`) additionally needs the NICER posteriors (§4). `run_sampling.py` writes into `priors/`,
the two `apply_*` scripts into `posteriors/` (both folders are created if
missing). Each script writes a `.pt` and never edits its input;
`apply_*` also stash traceability fields (`weights_preJ`, `heavy_mass_constraint`,
`log_L_nicer_kde`, …) alongside the new weights.

## Comparison runs

Four further scripts write the comparison inputs of the analysis notebook:
`apply_kde_nicer_J0614.py` and `apply_pqcd_termination.py` into `posteriors/`,
`apply_pqcd_annala_gp.py` and `run_sampling_unconditional.py` into `priors/`.
None of them edits its input.

| Script | Does | Draws / TOV? |
|--------|------|--------------|
| `apply_kde_nicer_J0614.py` | Re-reweights the KDE `.pt` with the NICER posterior of PSR J0614−3329 (Mauviard+25, or Miller+26 with `--analysis miller`), in place of J0437 and in addition to it. Only the NICER term is recomputed. Writes `posterior_J0614_mauviard_replaces_J0437.pt` and `posterior_plus_J0614_mauviard.pt` (`…J0614_miller…` with `--analysis miller`). | no |
| `apply_pqcd_termination.py` | Re-scores the KDE `.pt` with the pQCD likelihood imposed at the end of the density grid (\(8\,n_0\)) instead of at \(n_\mathrm{TOV}\) and rebuilds the weights. Only the pQCD term is recomputed. Writes `posterior_pqcd_at_8n0.pt`. | no |
| `apply_pqcd_annala_gp.py` | Scores the Gaussian-process draws of Annala et al. 2023 with the same pQCD likelihood at \(n_\mathrm{TOV}\), \(8\,n_0\), \(10\,n_s\) and \(n_\mathrm{TOV}+1.0,\,1.5,\,2.5\,n_s\). Writes `gp_pqcd_scores.npz` and `gp_pqcd_scores_shifted.npz`. | no |
| `run_sampling_unconditional.py` | Draws 10 000 curves from the DDPM prior with an empty conditioning mask (no χEFT anchors, no TOV). All draws are stored, with the flag of the causality filter. Writes `unconditional_samples.npz`. | draws only |

Data each script needs:

- `apply_kde_nicer_J0614.py` — the KDE `.pt` (`posteriors/posterior_baseline.pt`)
  and the NICER posteriors of `README_EXTERNAL_DATA.md` §4: J0740 and J0437, and
  J0614 in `external/zenodo_J0614/` (Mauviard) or `external/zenodo_614_Miller/`
  (Miller).
- `apply_pqcd_termination.py` — the KDE `.pt` and the pQCD data (§3).
- `apply_pqcd_annala_gp.py` — the pQCD data (§3) and
  `external/annala2023_GP/EoS_ensemble.pickle` (§5).
- `run_sampling_unconditional.py` — only the trained model,
  `checkpoints/eos_ddpm_best_base_line.pt`.

The outputs of the first two and of `run_sampling_unconditional.py` are in the
Zenodo record of this work (§6); the GP scores of `apply_pqcd_annala_gp.py` are
not, so run it before the notebook.
