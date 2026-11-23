"""
De-normalization, causality filtering, and summary statistics.
"""

import torch


def denormalize_and_summarize(samples_norm, norm_mean, norm_std):
    """
    Convert samples from normalized to physical space and compute summaries.

    Parameters
    ----------
    samples_norm : (N, L) generated curves in normalized space
    norm_mean    : (L,) per-grid-point mean
    norm_std     : (L,) per-grid-point std

    Returns
    -------
    samples_phys : (N, L) physical c_s^2 curves
    mean_curve   : (L,) point-wise mean
    std_curve    : (L,) point-wise std
    median_curve : (L,) point-wise median
    q16, q84     : (L,) 16th / 84th percentiles
    """
    samples_phys = samples_norm * norm_std.unsqueeze(0) + norm_mean.unsqueeze(0)

    mean_curve   = samples_phys.mean(dim=0)
    std_curve    = samples_phys.std(dim=0)
    median_curve = samples_phys.median(dim=0).values
    q16          = samples_phys.quantile(0.16, dim=0)
    q84          = samples_phys.quantile(0.84, dim=0)

    return samples_phys, mean_curve, std_curve, median_curve, q16, q84


def filter_causal(samples_phys, cs2_min=0.0, cs2_max=1.0,
                  tolerance=0.0, floor=1.0e-3, return_clipped=False):
    """
    Causality and stability filter, with a tolerance for the noise of the
    network.

    A curve is kept if  cs2_min - tolerance <= c_s^2 <= cs2_max + tolerance
    at every grid point.  Among the kept curves,

      * a curve that lies inside [cs2_min, cs2_max] is returned exactly as
        drawn;
      * a curve with values outside that range (by less than `tolerance`,
        or it would not have been kept) is clipped to [floor, cs2_max].

    tolerance = 0 is the strict filter: only curves inside
    [cs2_min, cs2_max] are kept, and none is changed.

    Why: a Maxwell plateau is c_s^2 = 0, and the network returns it as zero
    plus noise (scatter about 0.003), so some plateau points come out
    slightly negative.  The strict filter then removes most plateau curves,
    the more often the wider the plateau.  The tolerance is set to five
    times the measured scatter (0.015); `floor` only keeps the pressure
    strictly increasing for the stellar-structure solver and is smaller
    than the noise.

    Parameters
    ----------
    samples_phys   : (N, L) physical c_s^2 curves
    cs2_min/max    : allowed range
    tolerance      : how far outside the range a value may lie
    floor          : value given to clipped points at the lower bound
    return_clipped : if True, also return the (N',) bool tensor marking
                     the kept curves that were clipped

    Returns
    -------
    filtered : (N', L) tensor
    clipped  : (N',) bool tensor (only if return_clipped)
    """
    lo = cs2_min - tolerance
    hi = cs2_max + tolerance
    keep = ((samples_phys >= lo) & (samples_phys <= hi)).all(dim=1)
    n_before = samples_phys.shape[0]
    filtered = samples_phys[keep]
    clipped = ((filtered < cs2_min) | (filtered > cs2_max)).any(dim=1)
    if bool(clipped.any()):
        filtered = filtered.clone()
        filtered[clipped] = filtered[clipped].clamp(min=floor, max=cs2_max)
    n_strict = int(filtered.shape[0] - int(clipped.sum()))
    print(f"  Causality filter {cs2_min} <= c_s^2 <= {cs2_max}, "
          f"tolerance {tolerance}: "
          f"kept {filtered.shape[0]}/{n_before} "
          f"({100 * filtered.shape[0] / max(n_before, 1):.1f}%)")
    print(f"    inside the range as drawn: {n_strict};  "
          f"within the tolerance, clipped to [{floor}, {cs2_max}]: "
          f"{int(clipped.sum())}")
    if return_clipped:
        return filtered, clipped
    return filtered


def summarize(samples_phys):
    """Recompute summary statistics on an arbitrary batch of curves."""
    if samples_phys.shape[0] == 0:
        L = samples_phys.shape[1] if samples_phys.ndim == 2 else 0
        nan_L = torch.full((L,), float('nan'))
        return nan_L, nan_L, nan_L, nan_L, nan_L

    if samples_phys.shape[0] == 1:
        row = samples_phys[0]
        zero_L = torch.zeros_like(row)
        return row, zero_L, row, row, row

    return (
        samples_phys.mean(dim=0),
        samples_phys.std(dim=0),
        samples_phys.median(dim=0).values,
        samples_phys.quantile(0.16, dim=0),
        samples_phys.quantile(0.84, dim=0),
    )