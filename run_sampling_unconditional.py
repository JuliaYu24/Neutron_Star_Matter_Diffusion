#!/usr/bin/env python3
"""
run_sampling_unconditional.py
=============================

Unconditional draws of the trained diffusion model: the same sampler as
run_sampling.py (eos_sampling.sampler.sample_ddpm, all denoising steps),
with an empty conditioning mask, so no chi-EFT anchor enters.  The draws
show what the network has learned from the training library before any
conditioning; they are compared with the library and with the
chi-EFT-conditioned prior in analysis/notebook_diagnostics_kde.ipynb
(section 4.1).

Every draw is stored as drawn, together with the flag of the draws that the
causality filter of run_sampling.py keeps (eos_sampling.postprocess.
filter_causal:  -CS2_TOLERANCE <= c_s^2 <= 1 + CS2_TOLERANCE on the whole
grid).  The filter itself, with its clipping, is applied when the file is
read.

Run from the project root:

    python run_sampling_unconditional.py
    python run_sampling_unconditional.py --device cuda

The draws are produced in chunks of CHUNK curves, chunk number i with the
seed SEED + i * CHUNK, and the output is rewritten after every chunk, so an
interrupted run resumes where it stopped and gives the same draws.

Output (OUT_PATH)
-----------------
    cs2_raw   (N, L) float32   c_s^2 on the density grid, all draws
    causal    (N,)   bool      kept by the causality filter
    grid      (L,)   float32   n_B / n0
    n_steps   int              denoising steps
    cs2_tolerance, cs2_floor   the filter settings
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

from eos_diffusion.inference import load_model      # noqa: E402
from eos_sampling.sampler import sample_ddpm        # noqa: E402


# ----------------------------------------------------------------------
# CONFIG  --  edit these (or override them on the command line)
# ----------------------------------------------------------------------
CHECKPOINT_PATH = "checkpoints/eos_ddpm_best_base_line.pt"     # same as run_sampling.py
OUT_PATH        = "priors/unconditional_samples.npz"

N_SAMPLES  = 10000
BATCH_SIZE = 500
CHUNK      = 500         # curves per saved chunk; multiple of BATCH_SIZE
SEED       = 7
DEVICE     = "auto"      # "auto", "cuda", "mps" or "cpu"

# Causality filter, same settings as in run_sampling.py.
CS2_BOUNDS    = (0.0, 1.0)
CS2_TOLERANCE = 0.015
CS2_FLOOR     = 1.0e-3
# ----------------------------------------------------------------------


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args():
    p = argparse.ArgumentParser(
        description="Unconditional draws of the trained diffusion model.")
    p.add_argument("--ckpt", default=CHECKPOINT_PATH)
    p.add_argument("--out", default=OUT_PATH)
    p.add_argument("--n", type=int, default=N_SAMPLES)
    p.add_argument("--batch", type=int, default=BATCH_SIZE)
    p.add_argument("--chunk", type=int, default=CHUNK)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--device", default=DEVICE)
    p.add_argument("--resample", action="store_true",
                   help="draw again even if the output exists")
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.ckpt):
        sys.exit(f"checkpoint not found: {args.ckpt}  (use --ckpt)")
    device = pick_device(args.device)
    model, schedule, config, norm, grid = load_model(args.ckpt, device)
    if norm is None or grid is None:
        sys.exit("checkpoint lacks normalisation or grid")
    mean, std = norm["mean"].float().cpu(), norm["std"].float().cpu()
    grid = grid.float().cpu()
    L = grid.shape[0]
    n_steps = int(schedule.T)
    mask, x_cond = torch.zeros(L), torch.zeros(L)      # empty mask: nothing is conditioned

    path, n_total = args.out, args.n
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    parts = []
    if os.path.exists(path) and not args.resample:
        z = np.load(path)
        if int(z["n_steps"]) != n_steps:
            sys.exit(f"{path} was drawn with {int(z['n_steps'])} steps, this run uses {n_steps}; "
                     f"use --resample or another --out")
        if float(z["cs2_tolerance"]) != CS2_TOLERANCE:
            sys.exit(f"{path} was flagged with the tolerance {float(z['cs2_tolerance'])}, this run uses "
                     f"{CS2_TOLERANCE}; use --resample or another --out")
        parts = [z["cs2_raw"]]
        if parts[0].shape[0] >= n_total:
            print(f"  {path}: {parts[0].shape[0]} draws already there; skipping (use --resample to redo)")
            return
        print(f"  {path}: resuming from {parts[0].shape[0]} draws")
    done = sum(p.shape[0] for p in parts)
    print(f"\n  sampling {n_total} UNCONDITIONAL (mask = 0 everywhere) curves, batch {args.batch}, "
          f"chunk {args.chunk}, device {device}, {n_steps} steps")
    t_start, n_start = time.time(), done
    while done < n_total:
        n = min(args.chunk, n_total - done)
        s = sample_ddpm(model, schedule, mask, x_cond, n_samples=n, batch_size=args.batch,
                        device=device, seed=args.seed + done)
        parts.append((s.float() * std + mean).numpy().astype(np.float32))
        done += n
        phys = np.concatenate(parts, 0)
        causal = np.all((phys >= CS2_BOUNDS[0] - CS2_TOLERANCE)
                        & (phys <= CS2_BOUNDS[1] + CS2_TOLERANCE), axis=1)
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, cs2_raw=phys, causal=causal, grid=grid.numpy(),
                            n_steps=n_steps, cs2_tolerance=CS2_TOLERANCE, cs2_floor=CS2_FLOOR)
        os.replace(tmp, path)
        el = time.time() - t_start
        rate = (done - n_start) / el if el > 0 else float("nan")
        print(f"  {done}/{n_total} saved to {path}  (causal so far {100 * causal.mean():.1f}%;  "
              f"{el / 3600:.2f} h elapsed, ~{(n_total - done) / rate / 3600:.2f} h left)")
    print("\n  done.")


if __name__ == "__main__":
    main()
