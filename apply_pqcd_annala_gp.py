#!/usr/bin/env python3
"""
apply_pqcd_annala_gp.py
=======================

Scores the Gaussian-process (GP) draws of Annala et al. 2023
(EoS_ensemble.pickle, Zenodo 10101447) with the marginalized pQCD likelihood
of Komoltsev et al. 2024 -- the same eos_sampling.pqcd code that scores the
diffusion samples in run_sampling.py and apply_pqcd_termination.py -- at
several termination densities:

    n_TOV            each draw's own maximum-mass central density
    8 n0             the end of the diffusion density grid
    10 n_s           the termination of the published GP analysis
    n_TOV + 1.0, 1.5, 2.5 n_s   (capped at 10 n_s)

Only the draws with a turnover of the mass sequence and n_TOV <= 8 n0 are
scored, the same condition as for the diffusion samples.

Uses only the GP's own thermodynamics: p and e at the termination point come
from the released arrays (GeV/fm^3), mu = (e + p) / n.  n_TOV is refined from
the 50-point grid by a parabola through M(n_c) around its maximum.

Run from the project root:

    python apply_pqcd_annala_gp.py
    python apply_pqcd_annala_gp.py --n-jobs 4

Outputs (OUT_DIR)
-----------------
gp_pqcd_scores.npz           idx (rows of the pickle that are scored),
                             nTOV, 8n0, 10ns: log L_pQCD at these terminations
gp_pqcd_scores_shifted.npz   idx_sel, p10, p15, p25: log L_pQCD at
                             n_TOV + 1.0, 1.5, 2.5 n_s
Both are read by analysis.comparisons.load_gp (notebook_diagnostics_kde.ipynb).

Run time: loading about 1 min, then six times about 10^5 pQCD evaluations
(minutes with joblib; each worker first loads the Zenodo table, ~40 s).

pickle.load runs code stored in the file; use it only on the Zenodo file.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from analysis.comparisons import interp_loglog, parabola_peak, TOV_MAX   # noqa: E402

try:
    from joblib import Parallel, delayed
    _HAS_JOBLIB = True
except ImportError:
    _HAS_JOBLIB = False


# ----------------------------------------------------------------------
# CONFIG  --  edit these (or override them on the command line)
# ----------------------------------------------------------------------
GP_PICKLE = "external/annala2023_GP/EoS_ensemble.pickle"
OUT_DIR   = "priors"

# Same file as PQCD_CONFIG["data_path"] in run_sampling.py.
PQCD_DATA_PATH = ("external/zenodo_15407795/"
                  "eos_extensions_s-G-1p25-0p25_l-U-1-20_"
                  "meancs2-G-0.3-0.3_pQCD-25-40.h5")

N0 = 0.16                 # fm^-3
TERMS_N0 = {"nTOV": None, "8n0": 8.0, "10ns": 10.0}       # fixed terminations [n_s]
SHIFTS = (("p10", 1.0), ("p15", 1.5), ("p25", 2.5))       # terminations above n_TOV [n_s]
N_JOBS = -1               # joblib workers; 1 = serial
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
def _score_chunk(nT, pT, muT, data_path):
    """log L_pQCD for arrays of (n [fm^-3], p [MeV/fm^3], mu [MeV])."""
    from eos_sampling.pqcd import _get_marginalizer, pqcd_log_likelihood
    marg = _get_marginalizer(data_path)
    out = np.full(nT.size, -np.inf)
    for i in range(nT.size):
        try:
            out[i] = pqcd_log_likelihood(float(nT[i]), float(pT[i]), float(muT[i]), marg)
        except Exception:                                   # noqa: BLE001
            out[i] = -np.inf
    return out


def score(nT, pT, muT, data_path, n_jobs, label):
    N = nT.size
    t0 = time.time()
    par = _HAS_JOBLIB and n_jobs != 1 and N > 1000
    nw = (os.cpu_count() or 1) if n_jobs in (-1, None) else max(1, abs(int(n_jobs)))
    nch = int(min(N, 8 * nw)) if par else int(min(N, 40))
    b = np.linspace(0, N, nch + 1).astype(int)
    blocks = [(i, j) for i, j in zip(b[:-1], b[1:]) if j > i]
    print(f"  [{label}] {N} evaluations, {len(blocks)} blocks, "
        + (f"joblib n_jobs={n_jobs}" if par else "serial"))
    out = np.full(N, -np.inf)
    done = 0
    if par:
        try:
            gen = Parallel(n_jobs=n_jobs, return_as="generator")(
                delayed(_score_chunk)(nT[i:j], pT[i:j], muT[i:j], data_path)
                for i, j in blocks)
        except TypeError:
            gen = Parallel(n_jobs=n_jobs)(
                delayed(_score_chunk)(nT[i:j], pT[i:j], muT[i:j], data_path)
                for i, j in blocks)
        for (i, j), r in zip(blocks, gen):
            out[i:j] = r
            done += j - i
            print(f"    {done:>7d}/{N}  ({time.time() - t0:6.1f} s)", end="\r", flush=True)
    else:
        for i, j in blocks:
            out[i:j] = _score_chunk(nT[i:j], pT[i:j], muT[i:j], data_path)
            done += j - i
            print(f"    {done:>7d}/{N}  ({time.time() - t0:6.1f} s)", end="\r", flush=True)
    print()
    print(f"  [{label}] done in {time.time() - t0:.0f} s;  outside the pQCD window: "
        f"{np.mean(~np.isfinite(out)):.3f}")
    return out


def main():
    ap = argparse.ArgumentParser(
        description="Score the GP draws of Annala et al. 2023 with the pQCD "
                    "likelihood at n_TOV, 8 n0, 10 n_s and above n_TOV.")
    ap.add_argument("--gp", default=GP_PICKLE)
    ap.add_argument("--pqcd-data", default=PQCD_DATA_PATH)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--n-jobs", type=int, default=N_JOBS)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    data_path = os.path.abspath(args.pqcd_data)
    if not os.path.exists(data_path):
        sys.exit(f"pQCD data file not found: {data_path}  (use --pqcd-data)")

    print("=" * 78)
    print("  apply_pqcd_annala_gp:  GP draws scored with the pQCD likelihood")
    print("=" * 78)
    import pandas as pd                                     # noqa: F401
    t0 = time.time()
    with open(args.gp, "rb") as fh:
        obj = pickle.load(fh)
    df = [o for o in obj if hasattr(o, "columns")][0]
    n = np.asarray([o for o in obj if not hasattr(o, "columns")][0], float)
    print(f"  GP file: {len(df)} draws, grid {n.size} points {n.min():.3f}-{n.max():.3f} n_s "
          f"(loaded in {time.time() - t0:.0f} s)")
    E = np.stack([np.asarray(c, float) for c in df["e"]]) * 1000.0     # MeV/fm^3
    P = np.stack([np.asarray(c, float) for c in df["p"]]) * 1000.0
    M = np.stack([np.asarray(c, float) for c in df["m"]])
    ti = np.asarray(df["TOV_index"], int)
    if M.shape[1] != n.size:
        sys.exit("m arrays are not on the density grid.")

    # ---- termination points ----------------------------------------------
    n_tov = parabola_peak(n, M, ti)
    fair = (ti < n.size - 1) & (n_tov <= TOV_MAX)
    idx = np.where(fair)[0]
    print(f"  draws with a turnover and n_TOV <= {TOV_MAX:g} n0: {idx.size} of {len(df)}")

    def at(nstar, rows):
        k = np.clip(np.searchsorted(n, nstar), 0, n.size - 1)
        e = interp_loglog(E[rows], n, k, nstar)
        p = interp_loglog(P[rows], n, k, nstar)
        nphys = nstar * N0
        return nphys, p, (e + p) / nphys

    # ---- pQCD at n_TOV, 8 n0 and 10 n_s ------------------------------------
    Lq = {}
    for k, val in TERMS_N0.items():
        ns = n_tov[idx] if val is None else np.full(idx.size, val)
        if val is not None and val > n.max() + 1e-9:
            sys.exit(f"termination {val} n_s beyond the GP grid")
        a, b, c = at(ns, idx)
        Lq[k] = score(a, b, c, data_path, args.n_jobs, f"pQCD at {k}")
    npz = os.path.join(args.out_dir, "gp_pqcd_scores.npz")
    np.savez_compressed(npz, idx=idx, **Lq)
    print(f"  wrote {npz}")

    # ---- pQCD at n_TOV + 1.0, 1.5, 2.5 n_s (capped at the GP grid end) ------
    res = {"idx_sel": np.arange(idx.size)}
    for lab, d in SHIFTS:
        ns = np.minimum(n_tov[idx] + d, n.max())
        print(f"  {lab}: termination {np.median(ns):.2f} n_s (median), capped at {n.max():g} n_s for "
              f"{100 * np.mean(n_tov[idx] + d > n.max()):.1f}%")
        a, b, c = at(ns, idx)
        res[lab] = score(a, b, c, data_path, args.n_jobs, f"pQCD at n_TOV + {d:g}")
    npz = os.path.join(args.out_dir, "gp_pqcd_scores_shifted.npz")
    np.savez_compressed(npz, **res)
    print(f"  wrote {npz}")
    print("\n  done.")


if __name__ == "__main__":
    main()
