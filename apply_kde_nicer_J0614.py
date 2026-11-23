#!/usr/bin/env python3
"""
apply_kde_nicer_J0614.py
========================

Two data-robustness checks with the NICER mass-radius posterior of
PSR J0614-3329 (Mauviard et al. 2025, ST+PDT headline run):

    swap : J0614 instead of J0437
           NICER = J0030 (summary) + J0740 (KDE) + J0614 (KDE)
    add  : J0614 in addition to the conditioning pulsars
           NICER = J0030 (summary) + J0740 (KDE) + J0437 (KDE) + J0614 (KDE)

Same operation as the Miller+25 variant of J0437: only the NICER term is
recomputed, on the cached M / R / Lambda of an existing posterior .pt.  No
new diffusion samples and no TOV solves; the GW, M_max and pQCD log-L are
carried over from the input unchanged.

Which J0614 posterior
---------------------
--analysis mauviard (default)  Mauviard et al. 2025, X-PSI, NICER + XMM.
--analysis miller              Miller et al. 2026 (arXiv:2609.00965),
                               independent analysis, NICER only.
Both go through the KDE path, each with its own published priors divided
out (J0614_KDE and J0614_KDE_MILLER below) -- the same pair of conventions
as J0437_KDE and J0437_KDE_MILLER in eos_sampling/astro_configs.py.

How it works
------------
The reweighting is done by apply_kde_nicer.main(), called with the input,
the output and a different pulsar list -- exactly how the Miller variant
differs from the headline.  J0614 goes through the "kde" mode of
eos_sampling/reweighting.py (build_nicer_kde, _nicer_kde_term) with its own
published priors divided out, so it enters with the same KDE likelihood as
J0740 and J0437 (Methods).  This file
  (i)   defines the J0614 entry (J0614_KDE below),
  (ii)  checks that the input can be re-reweighted and that the pulsar list
        stored in it reproduces its own NICER term (regression check), and
  (iii) prints and saves a before/after table.
The pulsar lists are built from the list stored in the input .pt
(out["nicer_pulsars_kdenicer"]), so each output differs from the input by
J0614 and nothing else.

Use
---
Run it where apply_kde_nicer.py and eos_sampling/ live:

    python apply_kde_nicer_J0614.py                 # both checks
    python apply_kde_nicer_J0614.py --mode swap     # only J0614 instead of J0437
    python apply_kde_nicer_J0614.py --mode add      # only J0614 added
    python apply_kde_nicer_J0614.py --analysis miller   # both, Miller+26

    # if the J0740 / J0437 sample files are not found automatically:
    python apply_kde_nicer_J0614.py \
        --j0740 /path/to/J0740_gamma_NxX_lp40k_se001_mrsamples_post_equal_weights.dat \
        --j0437 /path/to/nlive20000_expf3.3_noCONST_noMM_tol0.1post_equal_weights.dat

Input  (--in, default posteriors/posterior_baseline.pt):
        a KDE posterior written by apply_kde_nicer.py.  Never modified.
Output (--outdir, default posteriors):
    <stem>_J0614_mauviard_replaces_J0437.pt     swap
    <stem>_plus_J0614_mauviard.pt               add
    <stem>_J0614_mauviard_comparison.csv        input vs swap vs add
(<stem> is the name of the input without ".pt" and without a final "_baseline",
"posterior" for the default input; with --analysis miller the names carry
"J0614_miller" instead of "J0614_mauviard").
The .pt files have the layout apply_kde_nicer.py writes, so
notebook_diagnostics_kde.ipynb reads them through OUTPUT_PATH as usual, and
apply_pqcd_termination.py (--in / --out) or apply_heavy_mass_constraint.py
(IN_PATH) can be run on them in the usual order.

Data needed
-----------
  J0614  external/zenodo_J0614/Headline_Contours_and_Samples.tar.gz from the Zenodo
         deposit of Mauviard+25 (first version: zenodo.org/records/15603406).
         The samples file is extracted from the archive on first use.
         With --analysis miller instead:
         external/zenodo_614_Miller/J0614_NICER_rm.txt
         (Zenodo 10.5281/zenodo.22131748).
  J0740  Salmi+24 samples      (README_EXTERNAL_DATA.md, section 4)
  J0437  Choudhury+24 samples  (same; needed for "add" and for the
                                regression check)
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import tarfile
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import apply_kde_nicer as base                      # noqa: E402
from eos_sampling.reweighting import (              # noqa: E402
    LIKELIHOOD_VERSION,
    _nicer_kde_term,
    _nicer_term_line_integral,
    _stable_branch,
    per_sample_fiducials,
    prepare_nicer_kde_pulsars,
    weighted_quantile,
)
from eos_sampling.astro_configs import NICER_PULSARS_KDE   # noqa: E402


# ----------------------------------------------------------------------
# CONFIG  --  edit these (or override them on the command line)
# ----------------------------------------------------------------------
IN_PT  = "posteriors/posterior_baseline.pt"   # headline KDE posterior (J0030 + J0740 + J0437)
OUTDIR = "posteriors"

J0614_TARBALL = "external/zenodo_J0614/Headline_Contours_and_Samples.tar.gz"
J0614_MEMBER  = ("Headline_Contours_and_Samples/samples/"
                 "J0614_ST+PDT_Headline_MR_samples_post_equal_weights.dat")
J0614_SAMPLES = "external/zenodo_J0614/" + J0614_MEMBER     # where `tar -xzf` puts it

# ============================================================
#  J0614-3329 -- Mauviard+25 (arXiv:2506.14883), ST+PDT headline
# ============================================================
# Same structure as J0740_KDE / J0437_KDE in eos_sampling/astro_configs.py.
#
# Samples: equal-weight, 200,947 rows, columns (M [M_sun], R_eq [km]) --
# the Zenodo README states mass first for the samples file (the CONTOUR
# files are the other way round, radius first).
#
# Priors of the underlying X-PSI analysis (their Sec. 3.3 and Table 4):
#   M     ~ N(1.44, 0.07) M_sun, MeerKAT radio timing (Miles+25).  Listed as
#           an independent Gaussian next to the sin(i) prior, so the
#           marginal mass prior factorises out, as for J0437.
#   R_eq  ~ U(6, 16) km, restricted by the compactness condition
#           R_pol / r_g(M) > 3.  NOTE the lower edge is 6 km here, not the
#           4.43 km of the J0740 / J0437 analyses.
# The radio mass is divided out and re-added once as an independent
# Gaussian (mass_prior == mass_likelihood, so the two cancel and only the
# radius-prior normalisation survives), exactly as for J0740 and J0437.
J0614_KDE = {
    "name":             "PSR J0614-3329 (Mauviard+25, KDE)",
    "mode":             "kde",
    "samples_path":     J0614_SAMPLES,
    "samples_columns":  (0, 1),
    "bandwidth_factor": 1.0,
    "mass_prior":       {"type": "gaussian", "M": 1.44, "sigma": 0.07},
    "radius_prior":     {"type": "uniform_km", "lo": 6.0, "hi": 16.0,
                         "compactness_lo": 3.0},
    "mass_likelihood":  {"type": "gaussian", "M": 1.44, "sigma": 0.07},
}

# ============================================================
#  J0614-3329 -- Miller+26 (arXiv:2609.00965), three-circle model, NICER only
# ============================================================
# Independent analysis of the same pulsar: the analogue of J0437_KDE_MILLER
# in eos_sampling/astro_configs.py, and built the same way.
#
# Samples: Zenodo 10.5281/zenodo.22131748, file J0614_NICER_rm.txt, the
# WEIGHTED radius and mass samples of the favoured model.  Its header gives
# the columns as (R_eq [km], M [M_sun], weight) -- the layout of the same
# group's J0437 deposit.  Before anything is written the driver also
# compares the weighted medians of the loaded samples with Table 5 of the
# paper.  The KDE consumes the weights natively (weights_column).
#
# Priors of the underlying analysis (their Table 1):
#   M ~ N(1.44, 0.07) M_sun (Miles+25) -- the same radio mass as Mauviard+25,
#       so mass_prior == mass_likelihood cancels here too.
#   c^2 R_e/(GM) in [3.2, 8.0].  Table 1 gives the range only; it is taken
#       as FLAT in the inverse compactness, the convention of the same
#       group's J0437 analysis, so at fixed M the radius is flat on
#       [3.2 r_g(M), 8.0 r_g(M)] and the normalisation goes as 1/M.
J0614_MILLER_SAMPLES = "external/zenodo_614_Miller/J0614_NICER_rm.txt"
J0614_KDE_MILLER = {
    "name":             "PSR J0614-3329 (Miller+26, KDE)",
    "mode":             "kde",
    "samples_path":     J0614_MILLER_SAMPLES,
    "samples_columns":  (1, 0),       # file is (R, M); we want (M, R)
    "weights_column":   2,
    "bandwidth_factor": 1.0,
    "mass_prior":       {"type": "gaussian", "M": 1.44, "sigma": 0.07},
    "radius_prior":     {"type": "uniform_compactness",
                         "lo_over_rg": 3.2, "hi_over_rg": 8.0},
    "mass_likelihood":  {"type": "gaussian", "M": 1.44, "sigma": 0.07},
}

# Regression check: before anything is written, recompute the NICER term of
# this many input samples with the pulsar list stored in the input and
# require it to reproduce the stored log_L_nicer.  This shows that the
# J0740 / J0437 sample files and the code found here are the ones the input
# was built with, so every shift below comes from J0614 alone.  0 disables.
N_REGRESSION   = 2000
REGRESSION_TOL = 1e-5          # nats

# Masses at which R and Lambda are tabulated (Extended Data Table of the
# data variants).
TARGET_MASSES = (1.4, 1.6, 2.08)
# ----------------------------------------------------------------------

ANALYSES = {
    # "M" / "R": published median and the tolerance within which the loaded
    # samples must reproduce it (wrong file or wrong columns otherwise).
    "mauviard": {"config": J0614_KDE, "tag": "J0614_mauviard",
                 "tarball": J0614_TARBALL,
                 "M": (1.44, 0.02), "R": (10.29, 0.05),
                 "quoted": "Mauviard+25 headline: 1.44 +0.06 -0.07 Msun, "
                           "10.29 +1.01 -0.86 km"},
    "miller":   {"config": J0614_KDE_MILLER, "tag": "J0614_miller",
                 "tarball": None,
                 "M": (1.436, 0.02), "R": (11.157, 0.10),
                 "quoted": "Miller+26 Table 5: 1.436 +0.072 -0.070 Msun, "
                           "11.16 +1.61 -1.27 km"},
}
VARIANTS = {
    #  key     (label,                  file suffix; {tag} from ANALYSES)
    "swap": ("J0614 replaces J0437", "_{tag}_replaces_J0437"),
    "add":  ("J0614 added",          "_plus_{tag}"),
}
PULSAR_KEYS = ("J0030", "J0740", "J0437", "J0614")


def _to_np(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _key(p):
    """Which pulsar a config entry describes ('J0437', ...), or None."""
    tag = f"{p.get('name', '')} {p.get('samples_path', '')}"
    for k in PULSAR_KEYS:
        if k in tag:
            return k
    return None


def _is_kde(p):
    return p.get("mode", "summary_gaussian") == "kde"


def _locate(path):
    """Absolute path of an existing data file, or None.

    The pipeline addresses external data relative to the project root
    ("external/zenodo_J0740/..."), i.e. relative to wherever the script is
    started.  Look there first, then next to this file and up to two levels
    above it, with and without a leading "external/".
    """
    if os.path.isabs(path):
        return path if os.path.isfile(path) else None
    flat = path.split("external/", 1)[-1]
    roots = [os.getcwd(), HERE, os.path.dirname(HERE),
             os.path.dirname(os.path.dirname(HERE))]
    for root in roots:
        for rel in (path, flat, os.path.join("external", flat)):
            cand = os.path.normpath(os.path.join(root, rel))
            if os.path.isfile(cand):
                return cand
    return None


def _j0614_samples(path, tarball):
    """Path of the J0614 samples file, extracting it from the Zenodo
    archive if it is not on disk yet (only that one member is written)."""
    found = _locate(path)
    if found:
        return found
    if tarball is None:
        sys.exit(f"  J0614 samples not found: {path}\n"
                 f"  Download J0614_NICER_rm.txt from Zenodo "
                 f"10.5281/zenodo.22131748 into external/zenodo_614_Miller/, "
                 f"or pass --j0614 <file>.")
    tar = _locate(tarball)
    if tar is None:
        sys.exit(f"  J0614 samples not found: neither {path}\n"
                 f"  nor the archive {tarball}.\n"
                 f"  Put Headline_Contours_and_Samples.tar.gz of the "
                 f"Mauviard+25 Zenodo deposit into external/zenodo_J0614/, or pass "
                 f"--j0614 <samples file>.")
    target = (path if os.path.isabs(path) else
              os.path.join(os.path.dirname(tar), J0614_MEMBER))
    with tarfile.open(tar, "r:gz") as tf:
        try:
            src = tf.extractfile(J0614_MEMBER)
        except KeyError:
            src = None
        if src is None:
            sys.exit(f"  {tar} does not contain {J0614_MEMBER}")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
    print(f"  extracted J0614 samples from {os.path.basename(tar)}\n"
          f"    -> {target}")
    return target


def _resolve(pulsars, overrides):
    """Copy of a pulsar list with every KDE samples_path made absolute.
    Returns (list, missing) where missing names the files not found."""
    out, missing = [], []
    for p in pulsars:
        q = {k: v for k, v in p.items() if k != "kde"}
        if _is_kde(q):
            wanted = overrides.get(_key(q)) or q["samples_path"]
            found = _locate(wanted)
            if found is None:
                missing.append((q.get("name", "?"), wanted))
            else:
                q["samples_path"] = found
        out.append(q)
    return out, missing


def _nicer_term(M, R, L, idx, pulsars):
    """NICER log-L of the samples `idx`: the per-sample loop of
    apply_kde_nicer.main(), on the same functions."""
    prepared = prepare_nicer_kde_pulsars(pulsars, verbose=False)
    summ = [p for p in prepared if not _is_kde(p)]
    kde  = [p for p in prepared if _is_kde(p)]
    val = np.empty(len(idx), dtype=np.float64)
    for j, n in enumerate(idx):
        M_s, R_s, _ = _stable_branch(M[n], R[n], L[n])
        if M_s.size < 2:
            val[j] = -1.0e6 * (len(summ) + len(kde))
            continue
        v = 0.0
        if summ:
            v += _nicer_term_line_integral(M_s, R_s, summ)[0]
        if kde:
            v += _nicer_kde_term(M_s, R_s, kde)[0]
        val[j] = v
    return val


def _quantiles(fid, w):
    return {k: tuple(weighted_quantile(a, w, q) for q in (0.16, 0.50, 0.84))
            for k, a in fid.items()}


def _rows():
    rows = [(f"R({m})", f"R({m} Msun) [km]") for m in TARGET_MASSES]
    rows += [(f"Lambda({m})", f"Lambda({m} Msun)") for m in TARGET_MASSES]
    rows += [("M_TOV", "M_TOV [Msun]")]
    return rows


def _fmt(q, key):
    lo, med, hi = q
    if not np.isfinite(med):
        return "n/a"
    d = 0 if (key.startswith("Lambda") and med >= 100) else \
        1 if key.startswith("Lambda") else 2
    return f"{med:.{d}f} +{hi - med:.{d}f} -{med - lo:.{d}f}"


def parse_args():
    p = argparse.ArgumentParser(
        description="Re-reweight a KDE posterior .pt with PSR J0614-3329 "
                    "replacing J0437 (swap) and/or added to the "
                    "conditioning pulsars (add).")
    p.add_argument("--in", dest="in_pt", default=IN_PT,
                   help="KDE posterior written by apply_kde_nicer.py")
    p.add_argument("--outdir", default=OUTDIR,
                   help="where to write the outputs")
    p.add_argument("--mode", choices=("both", "swap", "add"), default="both")
    p.add_argument("--analysis", choices=tuple(ANALYSES), default="mauviard",
                   help="which J0614 posterior: Mauviard+25 (default) or "
                        "Miller+26")
    p.add_argument("--j0614", default=None,
                   help="J0614 samples file, if not at its default place")
    p.add_argument("--j0614-tarball", default=None)
    p.add_argument("--j0740", default=None,
                   help="J0740 samples file, if not found automatically")
    p.add_argument("--j0437", default=None,
                   help="J0437 samples file, if not found automatically")
    p.add_argument("--n-regression", type=int, default=N_REGRESSION)
    return p.parse_args()


def main():
    args = parse_args()
    modes = ("swap", "add") if args.mode == "both" else (args.mode,)
    A = ANALYSES[args.analysis]

    in_pt = args.in_pt
    if not os.path.exists(in_pt) and not os.path.isabs(in_pt):
        in_pt = os.path.join(HERE, in_pt)
    if not os.path.exists(in_pt):
        sys.exit(f"input posterior {args.in_pt!r} not found (looked in the "
                 f"current directory and in {HERE}).")
    in_pt  = os.path.abspath(in_pt)
    outdir = args.outdir
    if not os.path.isabs(outdir) and not os.path.isdir(os.path.dirname(outdir) or "."):
        outdir = os.path.join(HERE, outdir)
    outdir = os.path.abspath(outdir)
    stem   = os.path.basename(in_pt)
    stem   = stem[:-3] if stem.endswith(".pt") else stem
    stem   = stem[:-len("_baseline")] if stem.endswith("_baseline") else stem
    out_pt = {m: os.path.join(
                  outdir, stem + VARIANTS[m][1].format(tag=A["tag"]) + ".pt")
              for m in modes}
    out_csv = os.path.join(outdir, f"{stem}_{A['tag']}_comparison.csv")

    print("=" * 72)
    print(f"  apply_kde_nicer_J0614: {in_pt}")
    print(f"    J0614 posterior: {A['config']['name']}")
    for m in modes:
        print(f"    {VARIANTS[m][0]:<22s} -> {out_pt[m]}")
    print("=" * 72)

    # ------------------------------------------------------------------
    # 1. the input: what it is, and whether it can be re-reweighted
    # ------------------------------------------------------------------
    out = torch.load(in_pt, map_location="cpu", weights_only=False)
    r = out["reweighting"]

    ver = r.get("likelihood_version", 1)
    print(f"  likelihood version: input = {ver}, code = {LIKELIHOOD_VERSION}")
    if ver != LIKELIHOOD_VERSION:
        sys.exit("  likelihood versions differ; re-run run_sampling.py and "
                 "apply_kde_nicer.py before this check.")
    if "heavy_mass_constraint" in out:
        sys.exit("  the input carries the heavy-mass (J0952) factor, which is "
                 "not stored as a separate log-L term and would be dropped "
                 "silently.  Run this script on the KDE .pt, then "
                 "apply_heavy_mass_constraint.py on its output.")

    f64 = lambda k: np.asarray(_to_np(r[k]), dtype=np.float64)   # noqa: E731
    M, R, L = f64("M"), f64("R"), f64("Lambda")
    N = M.shape[0]
    lL_nicer = f64("log_L_nicer")
    truncated = np.asarray(_to_np(r.get("truncated", np.zeros(N, bool))),
                           dtype=bool)
    w_in = f64("weights")
    w_in = w_in / w_in.sum()
    ess_in = float(1.0 / np.sum(w_in ** 2))

    # The joint must be exactly NICER + GW + M_max (+ pQCD); otherwise
    # replacing the NICER term would silently drop some other factor.
    rebuilt = lL_nicer + f64("log_L_gw") + f64("log_L_mmax")
    terms = "NICER + GW + M_max"
    if "log_L_pqcd" in r:
        lp = f64("log_L_pqcd")
        rebuilt = rebuilt + np.where(np.isnan(lp), -np.inf, lp)
        terms += " + pQCD"
    lL_in = f64("log_weights") if "log_weights" in r else f64("log_L_exact")
    both = np.isfinite(lL_in) & np.isfinite(rebuilt)
    same = bool((np.isfinite(lL_in) == np.isfinite(rebuilt)).all())
    dev = float(np.abs(lL_in[both] - rebuilt[both]).max()) if both.any() else 0.0
    if not same or dev > 1e-6:
        sys.exit(f"  log-weights of the input are not {terms} (max deviation "
                 f"{dev:.3g} nats, finiteness pattern "
                 f"{'equal' if same else 'different'}); it carries another "
                 f"factor and cannot be re-reweighted here.")
    print(f"  N = {N} samples ({int(truncated.sum())} truncated upstream), "
          f"ESS = {ess_in:.1f}")
    print(f"  joint log-L = {terms}   [verified, max deviation "
          f"{dev:.1e} nats]")
    if "pqcd_termination" in out:
        print("  NOTE: the input was re-scored by apply_pqcd_termination.py "
              f"({out['pqcd_termination'].get('mode')}).  The new weights "
              "keep that pQCD term; the *_nTOV traceability fields copied "
              "into the outputs still describe the INPUT pulsar set.")

    # ------------------------------------------------------------------
    # 2. pulsar lists: the input's own list, with J0614 swapped in / added
    # ------------------------------------------------------------------
    stored = out.get("nicer_pulsars_kdenicer", None)
    if stored is None:
        print("  NOTE: the input stores no pulsar list (not an "
              "apply_kde_nicer.py output); using NICER_PULSARS_KDE from "
              "astro_configs.py as the reference list, regression check off.")
        ref_list = list(NICER_PULSARS_KDE)
    else:
        ref_list = list(stored)
    keys = [_key(p) for p in ref_list]
    print("  pulsars in the input:")
    for p in ref_list:
        print(f"    - {p.get('name', '?')}")
    if "J0614" in keys:
        sys.exit("  the input already contains J0614; refusing to apply it "
                 "a second time.")
    if "swap" in modes and keys.count("J0437") != 1:
        sys.exit("  --mode swap needs exactly one J0437 entry in the input's "
                 f"pulsar list (found {keys.count('J0437')}).")

    j0614 = dict(A["config"])
    j0614["samples_path"] = _j0614_samples(
        args.j0614 or j0614["samples_path"],
        args.j0614_tarball or A["tarball"])

    overrides = {"J0740": args.j0740, "J0437": args.j0437}
    ref_res, ref_missing = _resolve(ref_list, overrides)
    lists = {
        "swap": [j0614 if k == "J0437" else p
                 for p, k in zip(ref_res, keys)],
        "add":  ref_res + [j0614],
    }
    for m in modes:
        need = [(n, pth) for (n, pth) in ref_missing
                if any(p.get("name") == n for p in lists[m])]
        if need:
            sys.exit("  sample file(s) not found for --mode " + m + ":\n"
                     + "\n".join(f"    {n}: {pth}" for n, pth in need)
                     + "\n  They are addressed relative to the project root "
                       "(README_EXTERNAL_DATA.md, section 4).  Start the "
                       "script from there, or pass --j0740 / --j0437 with "
                       "the file paths.")

    print("\n  preparing pulsars...")
    try:
        kd = prepare_nicer_kde_pulsars([j0614], verbose=True)[0]["kde"]
    except (ValueError, IndexError) as err:
        sys.exit(f"  could not build the J0614 KDE from "
                 f"{j0614['samples_path']}:\n    {err}\n"
                 f"  The file does not have the layout this analysis assumes "
                 f"(samples_columns = {j0614['samples_columns']}, "
                 f"weights_column = {j0614.get('weights_column', None)}).  "
                 f"Check --analysis, or look at the first lines of the file "
                 f"and adjust those two entries of the config.")
    wk = (kd["weights"] if kd.get("weights", None) is not None
          else np.ones(kd["n_samples"]))
    qM = [weighted_quantile(kd["M_samples"], wk, q) for q in (.16, .50, .84)]
    qR = [weighted_quantile(kd["R_samples"], wk, q) for q in (.16, .50, .84)]
    print(f"  J0614 samples: M = {qM[1]:.3f} +{qM[2]-qM[1]:.3f} "
          f"-{qM[1]-qM[0]:.3f} Msun, R = {qR[1]:.2f} +{qR[2]-qR[1]:.2f} "
          f"-{qR[1]-qR[0]:.2f} km\n"
          f"  ({A['quoted']})")
    if (abs(qM[1] - A["M"][0]) > A["M"][1]
            or abs(qR[1] - A["R"][0]) > A["R"][1]):
        sys.exit("  the loaded samples do not reproduce the published "
                 "medians of this analysis: wrong file, or a column layout "
                 "other than samples_columns / weights_column in the config.  "
                 "Check --analysis and --j0614.")

    # ------------------------------------------------------------------
    # 3. regression: the stored list must reproduce the stored NICER term
    # ------------------------------------------------------------------
    if stored is not None and args.n_regression > 0 and ref_missing:
        print("\n  WARNING: regression check SKIPPED, sample file(s) of the "
              "input's own pulsar list not found:")
        for n, pth in ref_missing:
            print(f"    {n}: {pth}")
        print("  Pass --j0437 <file> to enable it.")
    elif stored is not None and args.n_regression > 0:
        cand = np.where(~truncated & np.isfinite(lL_nicer))[0]
        k = min(args.n_regression, cand.size)
        top = cand[np.argsort(w_in[cand])[::-1][:k // 2]]
        rest = np.setdiff1d(cand, top)
        rnd = np.random.default_rng(0).choice(
            rest, size=min(k - top.size, rest.size), replace=False)
        sel = np.sort(np.concatenate([top, rnd]))
        print(f"\n  regression check on {sel.size} samples ({top.size} "
              f"heaviest + {rnd.size} random): the input's pulsar list must "
              f"reproduce its stored NICER term")
        chk = _nicer_term(M, R, L, sel, ref_res)
        dmax = float(np.abs(chk - lL_nicer[sel]).max())
        print(f"  max |delta log L_NICER| = {dmax:.2e} nats")
        if not dmax <= REGRESSION_TOL:
            sys.exit("  regression check FAILED: the J0740 / J0437 sample "
                     "files or the code found here are not the ones the "
                     "input was built with.  The comparison would mix that "
                     "difference with the effect of J0614; fix it first "
                     "(--j0740 / --j0437), or pass --n-regression 0 to "
                     "proceed anyway.")
        print("  -> regression check PASSED")

    # ------------------------------------------------------------------
    # 4. fiducials of the cached stars (identical for input and outputs;
    #    only the weights change)
    # ------------------------------------------------------------------
    t0 = time.time()
    fid = per_sample_fiducials(M, R, L, target_masses=TARGET_MASSES,
                               M_max_pred=r.get("M_max_pred", None))
    print(f"\n  fiducials R, Lambda at {TARGET_MASSES} Msun and M_TOV for "
          f"{N} samples: {time.time() - t0:.1f} s")
    cols = [("input", _quantiles(fid, w_in),
             {"ESS": ess_in, "ESS_nicer": r.get("ESS_nicer", float("nan"))})]
    del out, r, M, R, L, lL_nicer, rebuilt, lL_in

    # ------------------------------------------------------------------
    # 5. the reweighting itself: apply_kde_nicer.main() on each list
    # ------------------------------------------------------------------
    for m in modes:
        label = VARIANTS[m][0]
        print("\n" + "#" * 72)
        print(f"#  {label}")
        for p in lists[m]:
            print(f"#    - {p.get('name', '?')}")
        print("#" * 72)
        base.main(old_pt=in_pt, new_pt=out_pt[m], nicer_pulsars=lists[m])

        new = torch.load(out_pt[m], map_location="cpu", weights_only=False)
        rn = new["reweighting"]
        w_new = np.asarray(_to_np(rn["weights"]), dtype=np.float64)
        cols.append((label, _quantiles(fid, w_new),
                     {"ESS": float(rn["ESS"]),
                      "ESS_nicer": float(rn["ESS_nicer"])}))
        del new, rn

    # ------------------------------------------------------------------
    # 6. before / after
    # ------------------------------------------------------------------
    wid = 24
    print("\n" + "=" * 72)
    print("  weighted median and 68% credible interval")
    print("=" * 72)
    print(f"  {'':<20s}" + "".join(f"{c[0]:>{wid}s}" for c in cols))
    for key, lab in _rows():
        print(f"  {lab:<20s}"
              + "".join(f"{_fmt(c[1][key], key):>{wid}s}" for c in cols))
    for key, lab in (("ESS", "ESS (joint)"), ("ESS_nicer", "ESS (NICER alone)")):
        print(f"  {lab:<20s}"
              + "".join(f"{c[2][key]:>{wid}.1f}" for c in cols))

    os.makedirs(outdir, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        wr = csv.writer(f)
        head = ["quantity"]
        for c in cols:
            head += [f"{c[0]} q16", f"{c[0]} q50", f"{c[0]} q84"]
        wr.writerow(head)
        for key, lab in _rows():
            row = [lab]
            for c in cols:
                row += [f"{v:.6g}" for v in c[1][key]]
            wr.writerow(row)
        for key, lab in (("ESS", "ESS (joint)"), ("ESS_nicer", "ESS (NICER alone)")):
            row = [lab]
            for c in cols:
                row += ["", f"{c[2][key]:.6g}", ""]
            wr.writerow(row)

    print(f"\n  table saved to {out_csv}")
    print("  posteriors:")
    for m in modes:
        print(f"    {VARIANTS[m][0]:<22s} {out_pt[m]}")
    print("  -> set OUTPUT_PATH in notebook_diagnostics_kde.ipynb to one of "
          "them and Restart & Run All.")


if __name__ == "__main__":
    main()
