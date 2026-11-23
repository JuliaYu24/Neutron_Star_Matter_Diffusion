#!/usr/bin/env python3
"""
apply_pqcd_termination.py
=========================

Robustness check on where the pQCD likelihood is imposed.

The baseline scores each EOS with the Komoltsev+2024 marginalized pQCD
likelihood at its own TOV density, n_T = n_TOV
(PQCD_CONFIG["n_T_over_n0"] = "n_TOV" in run_sampling.py).  The c_s^2
posterior is, however, shown up to the end of the density grid (8 n0),
so the segment n_TOV < n_B <= 8 n0 of every curve is never confronted
with pQCD.  This script re-scores every cached sample with the termination
point moved to the end of the grid, so the whole displayed curve is the
part that has to connect to the pQCD anchor, and rebuilds the importance
weights.

Only the pQCD term is recomputed (thermodynamic integration of each cached
c_s^2 curve plus one call of the Zenodo marginalized likelihood).  No new
diffusion sampling and no TOV solves: the NICER, GW and M_max log-L, the
truncation mask and the cached M / R / Lambda arrays are carried over from
IN_PT unchanged.  Samples whose mass sequence does not turn over inside
the grid are rejected upstream, so every sample that carries weight has
n_TOV <= 8 n0 and the grid end is always at or above the stellar centre.

Order of the scripts
--------------------
    python run_sampling.py            # summary .pt   (pQCD at n_TOV)
    python apply_kde_nicer.py         # KDE .pt       (headline posterior)
    python apply_pqcd_termination.py  # this script, on the KDE .pt
The notebook analysis/notebook_diagnostics_kde.ipynb compares the two
placements (section 7.1); pointed at OUT_PT it gives the full set of
results for pQCD at 8 n0.  To add the J0952
heavy-mass constraint as well, run apply_heavy_mass_constraint.py on OUT_PT
(its IN_PATH), not the other way round: this script refuses an input that
already carries the heavy-mass factor.

Every CONFIG entry below can also be overridden on the command line, so the
robustness runs need no edits, e.g.

    python apply_pqcd_termination.py \
        --in  posteriors/posterior_J0437_miller.pt \
        --out posteriors/posterior_J0437_miller_pqcd_at_8n0.pt

Outputs
-------
OUT_PT                     copy of IN_PT with the pQCD term replaced:
    reweighting["log_L_pqcd"]                pQCD log-L at the new termination
    reweighting["weights"], ["log_weights"], ["log_L_exact"], ["ESS"],
    reweighting["ESS_pqcd"], ["pqcd_passed"], ["log_L_exact_premask"],
    reweighting["premask_terms"], ["truncated_weight_fraction"]   re-derived
    reweighting["pqcd_term_n_T"], ["pqcd_term_p_T"], ["pqcd_term_mu_T"]
                                             the new termination point
    reweighting["log_L_pqcd_nTOV"], ["weights_nTOV"], ["ESS_nTOV"], ...
                                             the originals, for traceability
    weighted_mean / weighted_std / weighted_q16 / weighted_q84   re-derived
    out["pqcd_termination"]                  what was done, and from what
  reweighting["pqcd_n_T"] and ["pqcd_mu_T"] are deliberately left as they
  are: the notebook reads them as the TOV-centre density and chemical
  potential (n_TOV, mu_TOV), which do not depend on where pQCD is imposed.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from eos_sampling.reweighting import (       # noqa: E402
    LIKELIHOOD_VERSION,
    N0_DEFAULT,
    _ess_from_logw,
    weighted_summary,
)
from eos_sampling.pqcd import pqcd_term      # noqa: E402

try:
    from joblib import Parallel, delayed
    _HAS_JOBLIB = True
except ImportError:
    _HAS_JOBLIB = False


# ----------------------------------------------------------------------
# CONFIG  --  edit these (or override them on the command line)
# ----------------------------------------------------------------------
IN_PT  = "posteriors/posterior_baseline.pt"
OUT_PT = "posteriors/posterior_pqcd_at_8n0.pt"

# Where the pQCD likelihood is imposed in the re-scored run:
#   "grid_end" : top of the density grid (8 n0 for the published grid)
#   a number   : fixed density in units of n0 (clipped to the grid top).
#                A value below a sample's own n_TOV would test pQCD inside
#                the star; the script reports the weight affected if so.
TERMINATION = "grid_end"

# Same file as PQCD_CONFIG["data_path"] in run_sampling.py.
PQCD_DATA_PATH = ("external/zenodo_15407795/"
                  "eos_extensions_s-G-1p25-0p25_l-U-1-20_"
                  "meancs2-G-0.3-0.3_pQCD-25-40.h5")

N_JOBS = -1            # joblib workers; 1 = serial.  Each worker loads the
                       # Zenodo table once (~40 s, ~80 MB).

# Regression check: before the main pass, re-evaluate the pQCD term at the
# STORED termination point (n_TOV) for this many samples and require it to
# reproduce the stored log_L_pqcd.  This shows that the recomputation (reference
# point, grid, data file, code) is the one the base run used, so any shift
# below comes from the termination point alone.  0 disables it.
N_REGRESSION   = 200
REGRESSION_TOL = 1e-6  # nats

# ----------------------------------------------------------------------


def _to_np(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


# ----------------------------------------------------------------------
# pQCD re-scoring
# ----------------------------------------------------------------------
def _pqcd_chunk(rows, n_T_over_n0, nB_grid, guidance, data_path, n0):
    """pQCD term for a block of c_s^2 curves.

    n_T_over_n0 : "grid_end", one float for the whole block, or an array
                  with one termination density (units of n0) per row.
    Returns (log_L, n_T, p_T, mu_T, errors); errors lists (row, message).
    """
    k = rows.shape[0]
    log_L = np.full(k, -np.inf)
    n_T   = np.full(k, np.nan)
    p_T   = np.full(k, np.nan)
    mu_T  = np.full(k, np.nan)
    errors = []
    for i in range(k):
        if isinstance(n_T_over_n0, str):
            spec = None                        # pqcd_term: top of the grid
        elif np.ndim(n_T_over_n0) == 0:
            spec = float(n_T_over_n0)
        else:
            spec = float(n_T_over_n0[i])
        cfg = {"data_path": data_path, "n_T_over_n0": spec, "n0": n0}
        try:
            lL, info = pqcd_term(rows[i], nB_grid, None, None,
                                 guidance_config=guidance, pqcd_config=cfg)
        except Exception as exc:               # recorded, reported below
            errors.append((i, repr(exc)))
            continue
        log_L[i] = lL
        n_T[i]  = info.get("n_T",  np.nan)
        p_T[i]  = info.get("p_T",  np.nan)
        mu_T[i] = info.get("mu_T", np.nan)
    return log_L, n_T, p_T, mu_T, errors


def rescore_pqcd(cs2, nB_grid, guidance, data_path, n0, n_T_over_n0,
                 n_jobs=-1, label="pQCD"):
    """Run _pqcd_chunk over all rows of cs2, in parallel when possible."""
    N = cs2.shape[0]
    per_row = not (isinstance(n_T_over_n0, str) or np.ndim(n_T_over_n0) == 0)
    use_parallel = _HAS_JOBLIB and n_jobs != 1 and N > 1
    if use_parallel:
        n_workers = os.cpu_count() if n_jobs in (-1, None) else abs(int(n_jobs))
        n_chunks = int(min(N, max(1, 8 * max(1, n_workers or 1))))
    else:
        n_chunks = int(min(N, 50))
    bounds = np.linspace(0, N, n_chunks + 1).astype(int)
    blocks = [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]

    def _spec(a, b):
        return n_T_over_n0[a:b] if per_row else n_T_over_n0

    log_L = np.full(N, -np.inf)
    n_T   = np.full(N, np.nan)
    p_T   = np.full(N, np.nan)
    mu_T  = np.full(N, np.nan)
    errors = []

    t0 = time.time()
    done = 0
    print(f"  [{label}] {N} curves, {len(blocks)} blocks, "
          f"{'joblib n_jobs=' + str(n_jobs) if use_parallel else 'serial'}")

    def _store(a, res):
        nonlocal done
        lL, nT, pT, muT, err = res
        b = a + lL.size
        log_L[a:b], n_T[a:b], p_T[a:b], mu_T[a:b] = lL, nT, pT, muT
        errors.extend((a + i, msg) for i, msg in err)
        done += lL.size
        print(f"    {done:>7d}/{N}   ({time.time() - t0:6.1f} s)",
              end="\r", flush=True)

    if use_parallel:
        tasks = (delayed(_pqcd_chunk)(cs2[a:b], _spec(a, b), nB_grid,
                                      guidance, data_path, n0)
                 for a, b in blocks)
        try:
            gen = Parallel(n_jobs=n_jobs, verbose=0,
                           return_as="generator")(tasks)
        except TypeError:                        # joblib < 1.3
            gen = Parallel(n_jobs=n_jobs, verbose=0)(
                delayed(_pqcd_chunk)(cs2[a:b], _spec(a, b), nB_grid,
                                     guidance, data_path, n0)
                for a, b in blocks)
        for (a, _), res in zip(blocks, gen):
            _store(a, res)
    else:
        for a, b in blocks:
            _store(a, _pqcd_chunk(cs2[a:b], _spec(a, b), nB_grid,
                                  guidance, data_path, n0))
    print()

    if errors:
        print(f"  [{label}] {len(errors)}/{N} curves raised (weight 0); "
              f"first: row {errors[0][0]}: {errors[0][1]}")
        if len(errors) == N:
            raise RuntimeError(
                f"every pQCD evaluation raised; first error: {errors[0][1]}")
    return log_L, n_T, p_T, mu_T, len(errors)


def parse_args():
    p = argparse.ArgumentParser(
        description="Re-score a posterior .pt with the pQCD likelihood "
                    "imposed at the end of the density grid.")
    p.add_argument("--in",  dest="in_pt",  default=IN_PT)
    p.add_argument("--out", dest="out_pt", default=OUT_PT)
    p.add_argument("--term", default=str(TERMINATION),
                   help='"grid_end" or a density in units of n0')
    p.add_argument("--pqcd-data", default=PQCD_DATA_PATH)
    p.add_argument("--n-jobs", type=int, default=N_JOBS)
    p.add_argument("--n-regression", type=int, default=N_REGRESSION)
    a = p.parse_args()
    if a.term != "grid_end":
        try:
            a.term = float(a.term)
        except ValueError:
            p.error(f'--term must be "grid_end" or a number, got {a.term!r}')
    return a


def main():
    args = parse_args()
    in_pt, out_pt = args.in_pt, args.out_pt
    if os.path.abspath(in_pt) == os.path.abspath(out_pt):
        sys.exit("--out must differ from --in: the input is never edited.")

    print("=" * 72)
    print(f"  apply_pqcd_termination: {in_pt}")
    print(f"                     ->   {out_pt}")
    print("=" * 72)
    if not os.path.exists(in_pt):
        sys.exit(f"IN_PT {in_pt!r} not found.  Run run_sampling.py and "
                 f"apply_kde_nicer.py first.")

    out = torch.load(in_pt, map_location="cpu", weights_only=False)
    r = out["reweighting"]

    # ---- what this input is, and whether it can be re-scored -----------
    ver = r.get("likelihood_version", 1)
    print(f"  likelihood version: IN_PT = {ver}, code = {LIKELIHOOD_VERSION}")
    if ver != LIKELIHOOD_VERSION:
        sys.exit("  likelihood versions differ; re-run run_sampling.py "
                 "(and apply_kde_nicer.py) before this check.")
    if "log_L_pqcd" not in r:
        sys.exit("  IN_PT was produced with pQCD switched off "
                 "(no log_L_pqcd); there is no termination point to move.")
    if "pqcd_termination" in out:
        sys.exit("  IN_PT was already re-scored by this script "
                 f"({out['pqcd_termination'].get('mode')}).  Start from the "
                 "n_TOV file instead.")
    if "heavy_mass_constraint" in out:
        sys.exit("  IN_PT carries the heavy-mass (J0952) factor, which is "
                 "not stored as a separate log-L term.  Run this script on "
                 "the KDE .pt, then apply_heavy_mass_constraint.py on its "
                 "output.")

    nB_grid = _to_np(out["nB_grid"]).astype(np.float64)       # n_B / n0
    cs2     = _to_np(out["samples_phys"]).astype(np.float64)  # (N, L)
    N = cs2.shape[0]
    n0 = N0_DEFAULT
    ref = out["ref_point"]
    guidance = {"eps_ref": float(ref["eps_ref"]), "P_ref": float(ref["P_ref"])}
    print(f"  N = {N} curves on {nB_grid.size} points, "
          f"n_B/n0 in [{nB_grid[0]:.3f}, {nB_grid[-1]:.3f}]")
    print(f"  reference point: eps_ref = {guidance['eps_ref']:.4f}, "
          f"P_ref = {guidance['P_ref']:.4f} MeV/fm^3")

    f64 = lambda k: np.asarray(r[k], dtype=np.float64)        # noqa: E731
    lL_nicer, lL_gw, lL_mmax = f64("log_L_nicer"), f64("log_L_gw"), f64("log_L_mmax")
    lL_pqcd_old = np.where(np.isnan(f64("log_L_pqcd")), -np.inf, f64("log_L_pqcd"))
    lL_old = f64("log_weights") if "log_weights" in r else f64("log_L_exact")
    truncated = np.asarray(r.get("truncated", np.zeros(N, bool)), dtype=bool)
    nT_old  = f64("pqcd_n_T")                   # fm^-3, = n_TOV
    w_old = f64("weights")
    w_old = w_old / w_old.sum()

    # The joint must be exactly NICER + GW + M_max + pQCD, otherwise swapping
    # the pQCD term would silently drop some other factor.
    lL_astro = lL_nicer + lL_gw + lL_mmax
    rebuilt = lL_astro + lL_pqcd_old
    fin = np.isfinite(lL_old) | np.isfinite(rebuilt)
    same = (np.isfinite(lL_old) == np.isfinite(rebuilt))[fin].all()
    both = np.isfinite(lL_old) & np.isfinite(rebuilt)
    dev = (float(np.abs(lL_old[both] - rebuilt[both]).max())
           if both.any() else 0.0)
    if not same or dev > 1e-6:
        sys.exit(f"  log-weights of IN_PT are not NICER + GW + M_max + pQCD "
                 f"(max deviation {dev:.3g} nats, finiteness pattern "
                 f"{'equal' if same else 'different'}); this input carries "
                 f"another factor and cannot be re-scored here.")
    print(f"  joint log-L = NICER + GW + M_max + pQCD   [verified, "
          f"max deviation {dev:.1e} nats]")

    data_path = os.path.abspath(args.pqcd_data)
    if not os.path.exists(data_path):
        sys.exit(f"  pQCD data file not found: {data_path}\n"
                 f"  (README_EXTERNAL_DATA.md section 3)")
    if not os.path.exists(os.path.join(os.path.dirname(data_path),
                                       "eos_marginalization.py")):
        sys.exit(f"  eos_marginalization.py must sit next to {data_path}")

    # ---- 1. regression: reproduce the stored n_TOV pQCD term -------------
    pm = r.get("premask_terms", {}) or {}
    if args.n_regression > 0:
        cand = np.where(~truncated & np.isfinite(nT_old))[0]
        k = min(args.n_regression, cand.size)
        if k == 0:
            sys.exit("  no sample with a stored termination point; "
                     "cannot run the regression check.")
        top = cand[np.argsort(w_old[cand])[::-1][:k // 2]]
        rest = np.setdiff1d(cand, top)
        rng = np.random.default_rng(0)
        rnd = rng.choice(rest, size=min(k - top.size, rest.size), replace=False)
        sel = np.sort(np.concatenate([top, rnd]))
        print(f"\n  regression check on {sel.size} samples "
              f"({top.size} heaviest + {rnd.size} random): pQCD at the stored "
              f"n_TOV must reproduce IN_PT")
        lL_chk, _, _, _, _ = rescore_pqcd(
            cs2[sel], nB_grid, guidance, data_path, n0,
            n_T_over_n0=nT_old[sel] / n0, n_jobs=1, label="regression")
        ref_vals = lL_pqcd_old[sel]
        fin_eq = np.isfinite(lL_chk) == np.isfinite(ref_vals)
        both = np.isfinite(lL_chk) & np.isfinite(ref_vals)
        d = np.abs(lL_chk[both] - ref_vals[both])
        dmax = float(d.max()) if d.size else 0.0
        print(f"  max |delta log L_pQCD| = {dmax:.2e} nats, "
              f"finiteness mismatches = {int((~fin_eq).sum())}")
        if dmax > REGRESSION_TOL or not fin_eq.all():
            sys.exit("  regression check FAILED: this recomputation does not "
                     "reproduce the stored pQCD term (different reference "
                     "point, grid, data file or code version).  The comparison "
                     "would mix two effects; fix that first.")
        print("  -> regression check PASSED")

    # ---- 2. re-score every sample at the new termination point -----------
    term = args.term
    term_label = ("grid end (%.2f n0)" % nB_grid[-1] if term == "grid_end"
                  else "%.2f n0" % min(float(term), nB_grid[-1]))
    print(f"\n  re-scoring all {N} samples with pQCD imposed at {term_label}")
    lL_pqcd_new, nT_new, pT_new, muT_new, n_err = rescore_pqcd(
        cs2, nB_grid, guidance, data_path, n0, n_T_over_n0=term,
        n_jobs=args.n_jobs, label="pQCD @ " + term_label)
    lL_pqcd_new = np.where(np.isnan(lL_pqcd_new), -np.inf, lL_pqcd_new)
    lL_pqcd_new_premask = lL_pqcd_new.copy()
    lL_pqcd_new[truncated] = -np.inf                     # same policy as base

    # ---- 3. new joint log-L, weights, ESS --------------------------------
    lL_new = lL_astro + lL_pqcd_new
    lL_new[truncated] = -np.inf
    w_new, ess_new = _ess_from_logw(lL_new, N, context="joint, new termination")
    _, ess_pqcd_new = _ess_from_logw(lL_pqcd_new, N, context="pQCD, new termination")
    ess_old = float(r["ESS"])

    trunc_frac_new = float("nan")
    lL_new_premask = None
    if "log_L_nicer" in pm and "log_L_gw" in pm and "log_L_mmax" in pm:
        lL_new_premask = (np.asarray(pm["log_L_nicer"], float)
                          + np.asarray(pm["log_L_gw"], float)
                          + np.asarray(pm["log_L_mmax"], float)
                          + lL_pqcd_new_premask)
        if truncated.any() and np.isfinite(lL_new_premask).any():
            _w_pre, _ = _ess_from_logw(lL_new_premask, N,
                                       context="pre-truncation joint")
            trunc_frac_new = float(_w_pre[truncated].sum())
        elif not truncated.any():
            trunc_frac_new = 0.0

    live = ~truncated
    pass_old = np.isfinite(lL_pqcd_old) & live
    pass_new = np.isfinite(lL_pqcd_new) & live
    killed_w = float(w_old[pass_old & ~pass_new].sum())
    n_tov_n0 = nT_old / n0
    if term != "grid_end":
        below = live & np.isfinite(n_tov_n0) & (n_tov_n0 > min(float(term), nB_grid[-1]) + 1e-9)
        if below.any():
            print(f"  WARNING: the fixed termination lies below n_TOV for "
                  f"{int(below.sum())} samples carrying "
                  f"{100 * w_old[below].sum():.2f}% of the n_TOV posterior; "
                  f"for those pQCD is imposed inside the star.")

    print("\n" + "-" * 72)
    print(f"  pQCD finite (non-truncated samples): "
          f"n_TOV {int(pass_old.sum())}/{int(live.sum())}  ->  "
          f"{term_label} {int(pass_new.sum())}/{int(live.sum())}")
    print(f"  n_TOV-posterior weight on samples the new termination rejects "
          f"outright: {100 * killed_w:.2f}%")
    print(f"  ESS (joint):     {ess_old:9.1f}  ->  {ess_new:9.1f}   "
          f"({100 * ess_new / ess_old:.0f}%)")
    print(f"  ESS (pQCD only): {float(r.get('ESS_pqcd', np.nan)):9.1f}  ->  "
          f"{ess_pqcd_new:9.1f}")
    print(f"  weight discarded by the n_TOV <= 8 n0 cut: "
          f"{100 * float(r.get('truncated_weight_fraction', np.nan)):.2f}%  ->  "
          f"{100 * trunc_frac_new:.2f}%")
    print("-" * 72)

    # ---- 4. write the new .pt ---------------------------------------------
    wm, ws, q16c, q84c = weighted_summary(cs2, w_new)
    new_r = dict(r)
    new_r.update({
        "log_L_pqcd":          lL_pqcd_new,
        "pqcd_passed":         np.isfinite(lL_pqcd_new),
        "pqcd_term_n_T":       nT_new,
        "pqcd_term_p_T":       pT_new,
        "pqcd_term_mu_T":      muT_new,
        "log_L_exact":         lL_new,
        "log_weights":         lL_new,
        "weights":             w_new,
        "ESS":                 float(ess_new),
        "ESS_pqcd":            float(ess_pqcd_new),
        "truncated_weight_fraction": trunc_frac_new,
        # originals, n_TOV termination
        "log_L_pqcd_nTOV":     lL_pqcd_old,
        "pqcd_passed_nTOV":    np.asarray(r.get("pqcd_passed", pass_old)),
        "weights_nTOV":        w_old,
        "log_weights_nTOV":    lL_old,
        "ESS_nTOV":            ess_old,
        "ESS_pqcd_nTOV":       float(r.get("ESS_pqcd", np.nan)),
        "truncated_weight_fraction_nTOV":
            float(r.get("truncated_weight_fraction", np.nan)),
    })
    if lL_new_premask is not None:
        new_r["log_L_exact_premask_nTOV"] = r.get("log_L_exact_premask")
        new_r["log_L_exact_premask"] = lL_new_premask
        new_r["premask_terms"] = {**pm, "log_L_pqcd": lL_pqcd_new_premask}
    out_new = dict(out)
    out_new["reweighting"]   = new_r
    out_new["weighted_mean"] = wm
    out_new["weighted_std"]  = ws
    out_new["weighted_q16"]  = q16c
    out_new["weighted_q84"]  = q84c
    out_new["pqcd_termination"] = {
        "mode":        "grid_end" if term == "grid_end" else "fixed",
        "n_T_over_n0": float(nB_grid[-1]) if term == "grid_end"
                       else float(min(float(term), nB_grid[-1])),
        "source_pt":   os.path.abspath(in_pt),
        "data_path":   data_path,
        "ESS_before":  ess_old,
        "ESS_after":   float(ess_new),
        "n_errors":    int(n_err),
    }
    d = os.path.dirname(out_pt)
    if d:
        os.makedirs(d, exist_ok=True)
    torch.save(out_new, out_pt)
    print(f"\n  wrote {out_pt}")
    print("\n  done.")


if __name__ == "__main__":
    main()
