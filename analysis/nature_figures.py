"""
Nature-style combined figures for the EOS-diffusion paper.

Assembles the panels into single multi-panel images with bold,
unbracketed panel letters (a, b, c, ...) drawn inside each panel,
matching Nature's figure conventions.

One public function per paper figure:

  figure_prior_overview    -> Fig. "prior_overview" (2 x 2)
      a: bands of the training library, the unconditional draws, the
         chi-EFT-conditioned prior and the Gaussian-process prior
      b: the conditioned prior reweighted by each likelihood
      c, d: random draws of the two priors

  figure_peak_origin       -> Fig. "peak_origin" (2 x 2)
      a-c: posterior bands of both priors for three likelihood choices
      d: same-height test

  figure_diag_mr_2x2       -> Fig. "cs2_diagnostics" (2 x 2)
      a: c_s^2(n_B)   b: Delta(n_B)   c: P/P_free versus mu_B
      d: mass-radius posterior with NICER pulsars and Annala overlays

  figure_fiducials_forest  -> Fig. "fiducials_forest" (2 x 3 grid, a-f)

  figure_continuation      -> Supplementary Fig. "continuation" (2 x 2)

  figure_gamma_dc_si       -> Supplementary Fig. "gamma_dc" (a: gamma, b: d_c)

The diagnostics and mass-radius panels are drawn by the analysis.plots
functions (_save_single_diagnostic_panel and plot_M_R_band, called with
ax=...), so the per-panel style is that of the standalone figures.  This
module arranges the panels, adds the letters, and saves ONE file per
figure.

"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from eos_sampling.reweighting import weighted_quantile

try:                                # module dropped inside the package
    from .plots import (_save_single_diagnostic_panel, plot_M_R_band,
                        add_shared_diagnostics_legend, merge_pulsar_legend,
                        _wq_curve)
    from .diagnostics import _to_np, weights_from_log, kish
except ImportError:                 # module next to the notebook
    from analysis.plots import (_save_single_diagnostic_panel, plot_M_R_band,
                                add_shared_diagnostics_legend,
                                merge_pulsar_legend, _wq_curve)
    from analysis.diagnostics import _to_np, weights_from_log, kish


# ================================================================
# Panel letters -- Nature style: bold lowercase, no brackets
# ================================================================
def panel_label(ax, letter, *, x=0.03, y=0.97, fontsize=15, ha="left"):
    """Bold, unbracketed panel letter inside a panel corner (Nature style)."""
    ax.text(x, y, letter, transform=ax.transAxes,
            ha=ha, va="top",
            fontsize=fontsize, fontweight="bold", zorder=50)


def ntov_bar(ax, n_tov, w, color, y, *, half=0.022):
    """68% range of n_TOV/n0 as a bar with a tick at its median, drawn at the
    height y of the panel (axes fraction)."""
    n_tov = np.asarray(n_tov, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    ok = np.isfinite(n_tov) & np.isfinite(w) & (w > 0)
    q = _wq3(n_tov[ok], w[ok])
    tr = ax.get_xaxis_transform()
    ax.plot([q[0], q[2]], [y, y], color=color, lw=5, solid_capstyle="butt", zorder=6, transform=tr)
    ax.plot([q[1], q[1]], [y - half, y + half], color="0.1", lw=1.4, zorder=7, transform=tr)


# ================================================================
# Panel specs of the diagnostics panels (c_s^2, gamma, Delta, d_c)
# ================================================================
_SPEC_CS2 = ("$c_s^2$",
             dict(ylim=(-0.01, 0.82), causal=True, conformal_at=1.0 / 3.0,
                  show_anchors=True, diag_key="cs2", key="cs2"))
_SPEC_GAMMA = ("$\\gamma = \\mathrm{d}\\ln P / \\mathrm{d}\\ln\\varepsilon$",
               dict(ylim=(0, None), hline_at=1.0,
                    show_anchors=False, diag_key="gamma", key="gamma"))
_SPEC_DELTA = ("$\\Delta = 1/3 - P/\\varepsilon$",
               dict(ylim=None, hline_at=0.0,
                    show_anchors=False, diag_key="Delta", key="Delta"))
_SPEC_DC = ("$d_c = \\sqrt{\\Delta^2 + (\\Delta^\\prime)^2}$",
            dict(ylim=(0, None), hline_at=None,
                 show_anchors=False, diag_key="d_c", key="d_c"))


# ================================================================
# P/P_free panel
# ================================================================
def _shown(bands, support, support_min):
    """Band values where at least support_min of the ensemble is defined.

    `support` is the fraction of the ensemble weight defined at each point of
    the band's abscissa; columns below the threshold are NaN-filled and drop
    out of the figure.  Passing support=None leaves the band untouched.
    """
    bands = np.asarray(bands, dtype=np.float64)
    if support is None:
        return bands
    keep = np.asarray(support, dtype=np.float64) >= support_min
    return np.where(keep[None, :], bands, np.nan)


def _draw_pfree_panel(ax, mu_grid_MeV,
                      bands_this, bands_gp=None, bands_c4=None,
                      support_this=None, support_gp=None, support_c4=None,
                      support_min=0.30,
                      annala_quoted=(0.37, 0.43), pqcd_anchor_GeV=2.6,
                      gp_label="Annala 2023 GP", c4_label="Annala 2023 C4",
                      gp_color="darkorange", c4_color="purple",
                      label_fontsize=15, legend_fontsize=8.5):
    """P/P_free(mu_B) panel, as in section 12 of notebook_diagnostics_kde.ipynb.

    Each ensemble is drawn over its own mu_B support: given a support curve,
    the band is shown where at least `support_min` of that ensemble's weight
    is defined at that mu_B.
    """
    mu_GeV = np.asarray(mu_grid_MeV, dtype=np.float64) / 1000.0

    b_this = _shown(bands_this, support_this, support_min)
    ax.fill_between(mu_GeV, b_this[0], b_this[2],
                    color="steelblue", alpha=0.30,
                    label="This work (68% CI)")
    ax.plot(mu_GeV, b_this[1], color="steelblue", lw=2,
            label="This work median")

    if bands_gp is not None:
        b_gp = _shown(bands_gp, support_gp, support_min)
        ax.fill_between(mu_GeV, b_gp[0], b_gp[2],
                        color=gp_color, alpha=0.18,
                        label=f"{gp_label} (68% CI)")
        ax.plot(mu_GeV, b_gp[1], color=gp_color, lw=1.5, ls="--",
                label=f"{gp_label} median")

    if bands_c4 is not None:
        b_c4 = _shown(bands_c4, support_c4, support_min)
        ax.fill_between(mu_GeV, b_c4[0], b_c4[2],
                        color=c4_color, alpha=0.18,
                        label=f"{c4_label} (68% CI)")
        ax.plot(mu_GeV, b_c4[1], color=c4_color, lw=1.5, ls="--",
                label=f"{c4_label} median")

    if annala_quoted is not None:
        ax.axhspan(annala_quoted[0], annala_quoted[1],
                   color="gray", alpha=0.12,
                   label=(r"Annala+23 quoted: "
                          r"$P/P^\mathrm{free}(\mu_\mathrm{TOV}) "
                          r"= 0.40 \pm 0.03$"))
    if pqcd_anchor_GeV is not None:
        ax.axvline(pqcd_anchor_GeV, color="0.4", ls=":", lw=1.2,
                   label=(r"pQCD anchor: $\mu_B = "
                          f"{pqcd_anchor_GeV:.1f}$ GeV"))

    ax.set_xlabel(r"$\mu_B$ [GeV]", fontsize=label_fontsize)
    ax.set_ylabel(r"$P / P^\mathrm{free}$", fontsize=label_fontsize)
    ax.tick_params(axis="both", labelsize=15)
    ax.set_xlim(0.9, 2.7)
    ax.set_ylim(0.0, 0.85)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=legend_fontsize, loc="upper left", framealpha=0.95)
    return ax


# ================================================================
# Fig. diag_structure : 2 x 2
#   a c_s^2   b Delta   c P/P_free   d mass-radius
# ================================================================
def figure_diag_mr_2x2(nB_grid, cs2_arr, Delta_arr, weights,
                       M_arr, R_arr, *,
                       nB_known=None, cs2_known=None, cs2_err=None,
                       external_bands=None,
                       observed_pulsars=None,
                       mr_external_bands=None,
                       c4_mass_grid=None, c4_R_bands=None, c4_R_support=None,
                       mtov_bound=1.908,
                       mtov_bound_label=(r"$M_\mathrm{TOV} \geq "
                                         r"1.908\,M_\odot$ (J1614-2230)"),
                       mr_ylim=None, mr_legend_loc="lower left",
                       pfree_ymax=None,
                       mu_grid_MeV=None,
                       pfree_bands_this=None,
                       pfree_bands_gp=None,
                       pfree_bands_c4=None,
                       pfree_support_this=None,
                       pfree_support_gp=None,
                       pfree_support_c4=None,
                       pfree_support_min=0.30,
                       annala_quoted=(0.37, 0.43), pqcd_anchor_GeV=2.6,
                       q_low=0.16, q_high=0.84,
                       min_weight_frac=0.30,
                       M_max_quantile=0.90,
                       n_tov=None,
                       save_path=None,
                       figsize=(13.0, 9.8), dpi=300,
                       label_fontsize=15, letter_fontsize=15,
                       legend_fontsize=10.0):
    """
    Combined 2x2 figure:

        a  c_s^2(n_B)                b  Delta(n_B)
        c  P/P_free versus mu_B      d  mass-radius posterior

    The top row is local and versus baryon density, the bottom row is
    integrated and versus chemical potential or in the observable plane.
    gamma and d_c are shown in the Supplementary Information
    (figure_gamma_dc_si).

    Panels a and b are drawn by _save_single_diagnostic_panel and pick up
    the Annala overlays through external_bands;  panel c is drawn by
    _draw_pfree_panel and panel d by plot_M_R_band.  The shared legend sits
    on panel b, the panel whose curves fall away from the upper right.
    With n_tov (per-sample n_TOV/n0) a bar at the bottom of a and b gives the
    68% range of n_TOV with its median.
    """
    nB = _to_np(nB_grid)
    w = _to_np(weights).astype(np.float64)

    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # a -- c_s^2 (with anchors)
    ylab, opts = _SPEC_CS2
    _save_single_diagnostic_panel(
        nB, _to_np(cs2_arr).astype(np.float64), w, ylab, opts,
        nB_known=nB_known, cs2_known=cs2_known, cs2_err=cs2_err,
        external_bands=external_bands, q_low=q_low, q_high=q_high,
        save_path=None, label_fontsize=label_fontsize,
        draw_legend=False, ax=axes[0, 0])

    # b -- Delta, carrying the single shared legend (room for it above the curves)
    ylab, opts = _SPEC_DELTA
    opts = dict(opts, ylim=(None, 0.44))
    _save_single_diagnostic_panel(
        nB, np.asarray(Delta_arr, dtype=np.float64), w, ylab, opts,
        external_bands=external_bands, q_low=q_low, q_high=q_high,
        save_path=None, label_fontsize=label_fontsize,
        draw_legend=False, ax=axes[0, 1])
    if external_bands is not None:
        add_shared_diagnostics_legend(
            axes[0, 1],
            external_bands=external_bands,
            chi_eft_color="red",
            include_mu_tov=False, include_marczenko=False,
            loc="upper right", ncol=1, fontsize=legend_fontsize,
            labelspacing=0.35, handlelength=1.6, borderpad=0.3)
    if n_tov is not None:
        for ax in (axes[0, 0], axes[0, 1]):
            ntov_bar(ax, n_tov, w, "steelblue", 0.045)

    # c -- P/P_free
    _draw_pfree_panel(axes[1, 0], mu_grid_MeV,
                      pfree_bands_this, pfree_bands_gp, pfree_bands_c4,
                      support_this=pfree_support_this,
                      support_gp=pfree_support_gp,
                      support_c4=pfree_support_c4,
                      support_min=pfree_support_min,
                      annala_quoted=annala_quoted,
                      pqcd_anchor_GeV=pqcd_anchor_GeV)

    # The ensemble key is carried once, on b.  Panel c keeps only the two
    # entries that are specific to it, so nothing is repeated across panels.
    ax_pf = axes[1, 0]
    _h, _l = ax_pf.get_legend_handles_labels()
    _keep = [(h, s) for h, s in zip(_h, _l) if ("quoted" in s or "anchor" in s)]
    _lg = ax_pf.get_legend()
    if _lg is not None:
        _lg.remove()
    if pfree_ymax is not None:
        ax_pf.set_ylim(top=pfree_ymax)
    if _keep:
        ax_pf.legend([k[0] for k in _keep], [k[1] for k in _keep],
                     loc="upper left", fontsize=legend_fontsize, framealpha=0.95)

    # d -- mass-radius
    ax_mr = axes[1, 1]
    plot_M_R_band(M_arr, R_arr, weights,
                  observed_pulsars=observed_pulsars,
                  external_bands=mr_external_bands,
                  save_path=None,
                  q_low=q_low, q_high=q_high,
                  min_weight_frac=min_weight_frac,
                  M_max_quantile=M_max_quantile,
                  ax=ax_mr)

    if c4_mass_grid is not None and c4_R_bands is not None:
        c4b = _shown(c4_R_bands, c4_R_support, min_weight_frac)
        ax_mr.fill_betweenx(c4_mass_grid, c4b[0], c4b[2],
                            color="purple", alpha=0.18,
                            label="Annala 2023 (C4) 68% CI", zorder=2)
        ax_mr.plot(c4b[1], c4_mass_grid,
                   color="purple", lw=1.5, ls="--",
                   label="Annala 2023 (C4) median", zorder=3)

    if mtov_bound is not None:
        ax_mr.axhline(mtov_bound, color="0.5", ls=":", lw=1, alpha=0.6,
                      label=mtov_bound_label)

    handles, labels = ax_mr.get_legend_handles_labels()
    handles, labels, handler_map = merge_pulsar_legend(ax_mr, handles, labels)
    # d carries only the heavy-pulsar bound and the measurements;  the
    # band colours are already keyed on b.
    _pairs = [(h, s) for h, s in zip(handles, labels)
              if "This work" not in s and "Annala" not in s]
    leg = ax_mr.get_legend()
    if leg is not None:
        leg.remove()
    if mr_ylim is not None:
        ax_mr.set_ylim(*mr_ylim)
    ax_mr.legend([p[0] for p in _pairs], [p[1] for p in _pairs],
                 handler_map=handler_map,
                 loc=mr_legend_loc, fontsize=legend_fontsize, framealpha=0.95,
                 labelspacing=0.45, handlelength=1.6,
                 handletextpad=0.5, borderpad=0.3, borderaxespad=0.3)

    for ax, letter in zip(axes.flat[:2], "ab"):
        panel_label(ax, letter, fontsize=letter_fontsize)
    panel_label(axes[1, 0], "c", fontsize=letter_fontsize, x=0.97, ha="right")
    panel_label(ax_mr, "d", fontsize=letter_fontsize, x=0.97, ha="right")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"  Nature 2x2 diagnostics + structure figure saved to {save_path}")
    return fig, axes


# ================================================================
# Fig. gamma_dc : 1 x 2  (a: gamma, b: d_c)
# ================================================================
def figure_gamma_dc_si(nB_grid, gamma_arr, dc_arr, weights, *,
                       external_bands=None,
                       q_low=0.16, q_high=0.84,
                       save_path=None,
                       figsize=(14.0, 5.5), dpi=300,
                       label_fontsize=15, letter_fontsize=15,
                       legend_fontsize=10.0):
    """
    The polytropic index and the conformal distance:

        a  gamma(n_B)      b  d_c(n_B)

    Both panels are drawn by _save_single_diagnostic_panel.  The shared
    legend sits on a.
    """
    nB = _to_np(nB_grid)
    w = _to_np(weights).astype(np.float64)

    fig, (ax_g, ax_d) = plt.subplots(1, 2, figsize=figsize)

    ylab, opts = _SPEC_GAMMA
    _save_single_diagnostic_panel(
        nB, np.asarray(gamma_arr, dtype=np.float64), w, ylab, opts,
        external_bands=external_bands, q_low=q_low, q_high=q_high,
        save_path=None, label_fontsize=label_fontsize,
        draw_legend=False, ax=ax_g)
    if external_bands is not None:
        add_shared_diagnostics_legend(
            ax_g, external_bands=external_bands, chi_eft_color="red",
            include_chi_eft=False,          # neither panel here draws the anchors
            include_mu_tov=False, include_marczenko=False,
            loc="upper right", ncol=1, fontsize=legend_fontsize,
            labelspacing=0.35, handlelength=1.6, borderpad=0.3)

    ylab, opts = _SPEC_DC
    _save_single_diagnostic_panel(
        nB, np.asarray(dc_arr, dtype=np.float64), w, ylab, opts,
        external_bands=external_bands, q_low=q_low, q_high=q_high,
        save_path=None, label_fontsize=label_fontsize,
        draw_legend=False, ax=ax_d)

    panel_label(ax_g, "a", fontsize=letter_fontsize)
    panel_label(ax_d, "b", fontsize=letter_fontsize)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"  SI gamma + d_c figure saved to {save_path}")
    return fig, (ax_g, ax_d)


# ================================================================
# Fig. fiducials_forest : 2 x 3 grid, letters a-f
# ================================================================
# axis labels of the panels, by quantity
_FOREST_LABELS = {
    "R(1.4)":                 r"$R(1.4\,M_\odot)$",
    "R(2.08)":                r"$R(2.08\,M_\odot)$",
    "R(M_TOV)":               r"$R(M_\mathrm{TOV})$",
    "Lambda(1.4)":            r"$\Lambda(1.4\,M_\odot)$",
    "Lambda_tilde(GW170817)": r"$\tilde\Lambda$ (GW170817)",
    "M_TOV":                  r"$M_\mathrm{TOV}$",
}


def figure_fiducials_forest(quantities, ensemble_rows, lit_numeric,
                            weighted_quantiles_fn, *,
                            xlabels=None, skip_ensemble=None,
                            panels_per_row=3,
                            save_path=None, dpi=300,
                            letter_fontsize=15,
                            row_label_fontsize=11,
                            row_label_offset=7.0,
                            bottom_headroom=0.45,
                            top_headroom=0.9):
    """
    Forest plot of all quantities in one figure, with bold unbracketed
    panel letters.

    ensemble_rows : list of (label, per_sample_dict, weights, color),
        e.g. [("this work", per_sample_this, weights, "C0"), ...]
    lit_numeric   : the LIT_NUMERIC dict of published values.
    weighted_quantiles_fn : the notebook's _weighted_quantiles helper,
        called as fn(values, weights, qs=(0.16, 0.5, 0.84)).
    """
    skip_ensemble = skip_ensemble or {}

    def _stats(ps, w, key):
        if key not in ps:
            return None
        q_lo, med, q_hi = weighted_quantiles_fn(
            ps[key], w, qs=(0.16, 0.5, 0.84))
        if not np.isfinite(med):
            return None
        return (med, q_lo, q_hi)

    nQ   = len(quantities)
    ncol = panels_per_row
    nrow = (nQ + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol,
                             figsize=(5.2 * ncol, 2.0 + 0.62 * nrow * 6))
    axes = np.atleast_2d(axes).flatten()

    for ax_i, q in enumerate(quantities):
        ax = axes[ax_i]
        labels, positions, centers = [], [], []
        y = 0
        for label, ps, w, color in ensemble_rows:
            if q in skip_ensemble.get(label, set()):
                continue
            stats = _stats(ps, w, q)
            if stats is None:
                continue
            med, q16, q84 = stats
            ax.errorbar(med, y, xerr=[[med - q16], [q84 - med]],
                        fmt='o', color=color, capsize=4, lw=2,
                        markersize=7)
            labels.append(label)
            positions.append(y)
            centers.append(med)
            y += 1
        for label, stats in lit_numeric.get(q, {}).items():
            med, q16, q84 = stats
            ax.errorbar(med, y, xerr=[[med - q16], [q84 - med]],
                        fmt='s', color='gray', capsize=4, lw=1.5,
                        markerfacecolor='white', markersize=7)
            labels.append(label)
            positions.append(y)
            centers.append(med)
            y += 1

        ax.set_yticks(positions)
        ax.set_yticklabels([])
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis='x')
        unit = (xlabels or {}).get(q, "")
        ax.set_xlabel(_FOREST_LABELS.get(q, q) + (f" [{unit}]" if unit else ""), fontsize=15)
        ax.tick_params(axis="x", labelsize=15)
        # Open a gap of `top_headroom` rows ABOVE the top point (y=0) so the
        # bold panel letter has clear space and never overlaps the topmost
        # ("this work") error bar.  Axis is inverted, so the smaller number
        # is the visual top.
        ax.set_ylim(y - 0.5 + bottom_headroom, -0.5 - top_headroom)
        x_lo, x_hi = ax.get_xlim()
        span = x_hi - x_lo
        for pos, label, xc in zip(positions, labels, centers):
            frac = (xc - x_lo) / span if span > 0 else 0.5
            if frac < 0.30:
                ha = "left"
            elif frac > 0.70:
                ha = "right"
            else:
                ha = "center"
            ax.annotate(label, xy=(xc, pos),
                        xytext=(0, -row_label_offset),
                        textcoords="offset points",
                        ha=ha, va="top",
                        fontsize=row_label_fontsize, zorder=6)
        # Letter sits inside that gap, left-aligned, vertically centred in
        # the headroom band rather than at the very top of the axes.
        panel_label(ax, chr(ord("a") + ax_i), fontsize=letter_fontsize,
                    x=0.03, y=0.985)

    for i in range(nQ, len(axes)):
        axes[i].set_visible(False)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"  Nature forest figure saved to {save_path}")
    return fig, axes


# ================================================================
# Fig. prior_overview, Fig. peak_origin, Fig. continuation : the two
# priors and the placement of the pQCD likelihood
# ================================================================
C_THIS, C_GP, C_UNCOND, C_LIB = "steelblue", "darkorange", "seagreen", "0.45"
LFS, TFS = 15, 13


def _style(ax):
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=TFS)


def _wq3(v, w):
    """Weighted (q16, q50, q84)."""
    return np.array([weighted_quantile(v, w, q) for q in (0.16, 0.5, 0.84)])


def _bands_w(cs2, w):
    """Pointwise weighted 16/50/84% band, (3, L)."""
    return np.array([_wq_curve(cs2, w, q) for q in (0.16, 0.5, 0.84)])


def ablation_inputs(out, n0=0.16):
    """the four weightings of panel b: the prior and its three reweightings,
    and n_TOV/n0 of the draws with their weights in the full posterior"""
    r = out["reweighting"]
    cs2 = _to_np(out["samples_phys"]).astype(float)
    N = cs2.shape[0]
    T = {k: np.asarray(r[k], float) for k in ("log_L_nicer", "log_L_gw", "log_L_mmax", "log_L_pqcd")}
    for k in T:
        T[k] = np.where(np.isnan(T[k]), -np.inf, T[k])
    fin = np.ones(N, bool)
    for k in T:
        fin &= np.isfinite(T[k])
    w_full = np.asarray(r["weights"], float); w_full = w_full / w_full.sum()
    w_astro = weights_from_log(T["log_L_nicer"] + T["log_L_gw"] + T["log_L_mmax"])
    w_pqcd = weights_from_log(T["log_L_pqcd"])
    u = fin.astype(float) / fin.sum()
    B = {"prior": _bands_w(cs2, u), "+ pQCD": _bands_w(cs2, w_pqcd),
         "+ astro": _bands_w(cs2, w_astro), "+ astro + pQCD": _bands_w(cs2, w_full)}
    lab = {k: kish(w) for k, w in (("+ pQCD", w_pqcd), ("+ astro", w_astro), ("+ astro + pQCD", w_full))}
    n_tov = np.asarray(r["pqcd_n_T"], float) / n0
    ok = np.isfinite(n_tov) & (w_full > 0)
    return B, lab, int(fin.sum()), (n_tov[ok], w_full[ok])


def ablation_panel(ax, B, xs, K, nk, mu, sig, lab, nkeep, ntov):
    """panel b: the prior and its three reweightings; the bar at the top gives the
    68% range of n_TOV with its median, from ntov = (n_TOV/n0, weights)"""
    spec = [("prior",          None,      0.00, "#555555", 1.2, ":",  1.00, 2,
             r"$\chi$EFT inpainting  [$N=%d$]" % nkeep),
            ("+ pQCD",         None,      0.00, "#31a354", 1.4, "-.", 0.90, 3,
             r"$+$ pQCD  [ESS$=%.0f$]" % lab["+ pQCD"]),
            ("+ astro",        "#fdae6b", 0.12, "#d94801", 1.0, "--", 0.55, 3,
             r"$+$ astro  [ESS$=%.0f$]" % lab["+ astro"]),
            ("+ astro + pQCD", "#3182bd", 0.50, "#08519c", 1.8, "-",  1.00, 4,
             r"$+$ astro $+$ pQCD  [ESS$=%.0f$]" % lab["+ astro + pQCD"])]
    for key, fc, fa, ec, lw, ls, ea, z, lb in spec:
        b = B[key][:, :K]
        if fc is not None:
            ax.fill_between(xs, b[0], b[2], facecolor=fc, alpha=fa, edgecolor="none", zorder=z)
        ax.plot(xs, b[0], color=ec, lw=lw, ls=ls, alpha=ea, zorder=z + 0.4)
        ax.plot(xs, b[2], color=ec, lw=lw, ls=ls, alpha=ea, zorder=z + 0.4, label=lb)
    ax.plot(xs, B["+ astro + pQCD"][1, :K], color="#08519c", lw=2.2, zorder=4.6)
    ax.errorbar(nk, mu, yerr=sig, fmt="o", color="red", mec="darkred", ms=5, ecolor="darkred",
                elinewidth=1.2, capsize=3, zorder=20)
    ntov_bar(ax, ntov[0], ntov[1], "#08519c", 0.972)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.945),
              fontsize=9, framealpha=0.95, labelspacing=0.25, handlelength=2.4)


def figure_prior_overview(x, train, unc, cond, gp_n, gp_c, mu, sig, nk, rng, abl, *,
                          ndraw=80, save_path=None, dpi=300):
    """2x2:
    a  bands of the library, the unconditional draws, the conditioned prior and the GP prior
    b  the same prior reweighted by pQCD, by the astrophysical data, and by both (ablation_inputs);
       the bar at the top gives the 68% range of n_TOV with its median
    c  random draws of the chi-EFT-conditioned prior
    d  random draws of the GP prior
    All four share the axes, so a and b can be read against each other directly.
    cond and gp_c are the draws whose maximum-mass star lies inside the density grid.
    """
    K = len(x) - 2
    xs = x[:K]
    fig = plt.figure(figsize=(13.0, 10.0))
    gs = fig.add_gridspec(2, 2, hspace=0.22, wspace=0.16)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    # --- a: bands -----------------------------------------------------
    ax = ax_a
    hand, labs = [], []
    for A, c, al, lab in ((train, C_LIB, 0.35, "training library"),
                          (unc, C_UNCOND, 0.28, "diffusion, unconditional"),
                          (cond, C_THIS, 0.45, r"diffusion, $\chi$EFT-conditioned")):
        q = np.percentile(A[:, :K], [16, 50, 84], axis=0)
        ax.fill_between(xs, q[0], q[2], color=c, alpha=al, lw=0)
        ax.plot(xs, q[1], color=c if c != C_LIB else "0.2", lw=2.2)
        hand.append(Patch(facecolor=c, alpha=max(al, 0.4), edgecolor=c, lw=1.5))
        labs.append(lab + " (68%, median)")
    mga = gp_n <= 8.2
    qgp = np.percentile(gp_c[:, mga], [16, 50, 84], axis=0)
    ax.plot(gp_n[mga], qgp[0], color=C_GP, ls="--", lw=1.5, alpha=0.95)
    ax.plot(gp_n[mga], qgp[2], color=C_GP, ls="--", lw=1.5, alpha=0.95)
    ax.plot(gp_n[mga], qgp[1], color=C_GP, ls="--", lw=2.4)
    hand.append(plt.Line2D([], [], color=C_GP, ls="--", lw=2.0))
    labs.append("Gaussian-process prior (68% range, median)")
    q95 = np.percentile(train[:, :K], [2.5, 97.5], axis=0)
    for qq in q95:
        ax.plot(xs, qq, color="0.15", ls=":", lw=1.7)
    hand[0] = (hand[0], plt.Line2D([], [], color="0.15", ls=":", lw=1.7))
    labs[0] = "training library (68%, median; dotted: 95%)"
    ax.errorbar(nk, mu, yerr=sig, fmt="o", color="red", mec="darkred", ms=6, capsize=3, zorder=20)
    hand.append(plt.Line2D([], [], color="red", marker="o", mec="darkred", ls=""))
    labs.append(r"$\chi$EFT anchors")
    ax.set_ylim(0, 1.17)
    panel_label(ax, "a")
    from matplotlib.legend_handler import HandlerTuple
    ax.legend(hand, labs, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.5)}, loc="upper right",
              bbox_to_anchor=(0.94, 1.0), fontsize=7.5, framealpha=0.92, labelspacing=0.2,
              handlelength=2.4, ncol=1)
    # --- b: the data ablation -----------------------------------------
    ablation_panel(ax_b, abl[0], xs, K, nk, mu, sig, abl[1], abl[2], abl[3])
    panel_label(ax_b, "b")
    # --- c, d: draws --------------------------------------------------
    ib = rng.choice(cond.shape[0], ndraw, replace=False)
    for i in ib:
        ax_c.plot(xs, cond[i, :K], color=C_THIS, lw=0.8, alpha=0.7)
    ax_c.errorbar(nk, mu, yerr=sig, fmt="o", color="red", mec="darkred", ms=5, capsize=3, zorder=20)
    ax_c.text(0.97, 0.97, "diffusion prior\n$\\chi$EFT-conditioned\n%d random draws" % ndraw,
              transform=ax_c.transAxes, ha="right", va="top", fontsize=10,
              bbox=dict(fc="white", ec="0.8", alpha=0.9, boxstyle="round,pad=0.3"))
    ig = rng.choice(gp_c.shape[0], ndraw, replace=False)
    for i in ig:
        ax_d.plot(gp_n[mga], gp_c[i][mga], color=C_GP, lw=0.8, alpha=0.7)
    ax_d.text(0.97, 0.97, "Gaussian-process prior\nAnnala $et$ $al.$\n%d random draws" % ndraw,
              transform=ax_d.transAxes, ha="right", va="top", fontsize=10,
              bbox=dict(fc="white", ec="0.8", alpha=0.9, boxstyle="round,pad=0.3"))
    for ax_, L in ((ax_c, "c"), (ax_d, "d")):
        ax_.set_ylim(0, 1.17)
        panel_label(ax_, L)
    ax_b.set_ylim(0, 1.17)
    for ax_ in (ax_a, ax_b, ax_c, ax_d):
        ax_.set_xlim(0.3, 8.2)
        ax_.axhline(1 / 3, color="0.3", ls=":", lw=1.0)
        ax_.set_yticks(np.arange(0, 1.01, 0.2))
        ax_.set_xlabel(r"$n_B/n_0$", fontsize=LFS)
        ax_.set_ylabel(r"$c_s^2$", fontsize=LFS)
        _style(ax_)
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"  Prior overview figure saved to {save_path}")
    return fig, (ax_a, ax_b, ax_c, ax_d)


def _same_height_panel(ax, shd, d_8n0):
    """d_8n0: distance of 8 n0 above n_TOV (posterior median), for the label."""
    rows = [("ours", "astro", "astro", C_THIS, 0.35, False),
            ("ours", "pQCD at n_TOV", "$n_\\mathrm{TOV}$", C_THIS, 0.85, False),
            ("ours", "pQCD at 8 n0", f"$n_\\mathrm{{TOV}}$\n$+{d_8n0:.1f}$", C_THIS, 0.85, True),
            ("GP", "astro", "astro", C_GP, 0.35, False),
            ("GP", "pQCD at n_TOV", "$n_\\mathrm{TOV}$", C_GP, 0.85, False),
            ("GP", "pQCD at n_TOV+1.5", "$n_\\mathrm{TOV}$\n$+1.5$", C_GP, 0.85, True),
            ("GP", "published (pQCD at 10 n_s)", "publ.\n$(10n_0)$", C_GP, 0.85, True)]
    for i, (pr, lk, lab, col, al, hatch) in enumerate(rows):
        v, lo, hi = shd[(pr, lk)]
        xpos = i if i < 3 else i + 0.7
        ax.bar(xpos, v, 0.72, color=col, alpha=al, edgecolor="0.25",
               hatch="//" if hatch else None, zorder=3)
        ax.errorbar(xpos, v, yerr=[[v - lo], [hi - v]], fmt="none",
                    ecolor="0.2", capsize=3, zorder=4)
        ax.text(xpos, hi * 1.06, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_yscale("log"); ax.set_ylim(0.45, 8.0)
    ax.set_yticks([0.5, 1, 2, 4, 8]); ax.set_yticklabels(["0.5", "1", "2", "4", "8"])
    ax.set_xticks([0, 1, 2, 3.7, 4.7, 5.7, 6.7])
    ax.set_xticklabels([r[2] for r in rows], fontsize=9)
    ax.set_ylabel("likelihood ratio:\ndecline / no decline inside the star", fontsize=LFS - 2)
    ax.legend([Patch(facecolor="white", edgecolor="0.25", hatch="//")],
              [r"pQCD imposed above $n_\mathrm{TOV}$"], loc="upper left",
              bbox_to_anchor=(0.085, 1.0), fontsize=11, framealpha=0.95)


def figure_peak_origin(A, A8, gp_n, gp_c, gp_w, shd, d_8n0, *, save_path=None, dpi=300):
    """2x2:
    a-c  posterior bands of the diffusion prior and of the GP prior: astrophysical
         likelihoods alone, with pQCD at n_TOV, and with pQCD about 1.5 n0 higher;
         bars at the top give the 68% range of n_TOV with its median
    d    same-height test (_same_height_panel)
    A, A8: the draws used and their likelihoods with pQCD at n_TOV and at 8 n0;
    gp_w: the GP likelihoods "astro", "ntov", "p15" and n_TOV as "ntov_vals";
    d_8n0: distance of 8 n0 above n_TOV (posterior median with pQCD at 8 n0).
    """
    x = A["x"]; K = len(x) - 2; xs = x[:K]
    cols = [("astrophysics only", A["cs2"], A["L"]["astro"], gp_w["astro"]),
            (r"$+$ pQCD at $n_\mathrm{TOV}$", A["cs2"], A["L"]["joint"], gp_w["ntov"]),
            (r"$+$ pQCD at ($n_\mathrm{TOV}+$ about $1.5\,n_0$)", A8["cs2"], A8["L"]["joint"], gp_w["p15"])]
    ntov_ours = [A["n_tov"], A["n_tov"], A8["n_tov"]]
    fig, AX = plt.subplots(2, 2, figsize=(13.2, 10.4))
    axs = [AX[0, 0], AX[0, 1], AX[1, 0]]
    mg = gp_n <= 8.2
    for k, (ttl, cs, wo, wg) in enumerate(cols):
        ax = axs[k]
        wo = np.where(np.isfinite(wo), wo, 0.0); wo = wo / wo.sum()
        wg = np.where(np.isfinite(wg), wg, 0.0); wg = wg / wg.sum()
        qo = np.array([_wq3(cs[:, j].astype(float), wo) for j in range(K)])
        qg = np.array([_wq3(gp_c[:, j].astype(float), wg) for j in np.where(mg)[0]])
        ax.fill_between(gp_n[mg], qg[:, 0], qg[:, 2], color=C_GP, alpha=0.30, lw=0)
        ax.fill_between(xs, qo[:, 0], qo[:, 2], color=C_THIS, alpha=0.40, lw=0)
        ax.plot(gp_n[mg], qg[:, 1], color=C_GP, lw=2.2, ls="--")
        ax.plot(xs, qo[:, 1], color=C_THIS, lw=2.4)
        for nt, w, col, yy in ((gp_w["ntov_vals"], wg, C_GP, 0.985), (ntov_ours[k], wo, C_THIS, 0.945)):
            q = _wq3(np.asarray(nt, float), w)
            ax.plot([q[0], q[2]], [yy, yy], color=col, lw=5, solid_capstyle="butt", zorder=6)
            ax.plot([q[1], q[1]], [yy - 0.022, yy + 0.022], color="0.1", lw=1.4, zorder=7)
        ax.axhline(1 / 3, color="0.3", ls=":", lw=1.0)
        ax.set_title(ttl, fontsize=LFS - 1)
        ax.set_xlim(0.3, 8.2); ax.set_ylim(0, 1.03); ax.set_xlabel(r"$n_B/n_0$", fontsize=LFS)
        panel_label(ax, "abc"[k]); _style(ax)
    for ax in (AX[0, 0], AX[1, 0]):
        ax.set_ylabel(r"$c_s^2$", fontsize=LFS)
    axs[0].legend([Patch(facecolor=C_THIS, alpha=0.5), plt.Line2D([], [], color=C_THIS, lw=2.4),
                   Patch(facecolor=C_GP, alpha=0.4), plt.Line2D([], [], color=C_GP, lw=2.2, ls="--")],
                  ["diffusion prior (68%)", "its median", "GP prior (68%)", "its median"],
                  loc="lower right", fontsize=11.5, framealpha=0.93, ncol=2)
    _same_height_panel(AX[1, 1], shd, d_8n0)
    panel_label(AX[1, 1], "d"); _style(AX[1, 1])
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"  Peak-origin figure saved to {save_path}")
    return fig, AX


def figure_continuation(x, cs2_ours, ntov_ours, n_gp, cs2_gp, ntov_gp, mech_ours, mech_gp,
                        ours_pts, gp_pts, ours_astro, gp_astro, rng, *, save_path=None, dpi=200):
    """2x2:
    a, b  sixty random prior draws of the diffusion prior and of the GP prior (on its own
          grid) against the distance from their own n_TOV; grey inside the star
    c     change of the posterior weight when the pQCD likelihood is moved above n_TOV,
          against the mean c_s^2 over that range (rows of diagnostics.mechanism)
    d     c_s^2(n_TOV) against the density above n_TOV at which the pQCD likelihood is
          imposed; ours_pts, gp_pts: (distance, median, q16, q84); ours_astro, gp_astro:
          (median, q16, q84) with the astrophysical likelihoods alone
    """
    from matplotlib.gridspec import GridSpec
    import matplotlib.ticker as mticker
    fig = plt.figure(figsize=(15, 10.6))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.0, 0.9], hspace=0.28, wspace=0.6)
    ax_a, ax_b = fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4])
    ax_c, ax_d = fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:4])
    K = x.size - 2
    for ax, (cs, xx, nt, col, lab, L_) in (
            (ax_a, (cs2_ours[:, :K], x[:K], ntov_ours, C_THIS, "diffusion prior", "a")),
            (ax_b, (cs2_gp, n_gp, ntov_gp, C_GP, "Gaussian-process prior", "b"))):
        ii = rng.choice(cs.shape[0], 60, replace=False)
        for i in ii:
            ins = xx <= nt[i]
            ax.plot(xx[ins] - nt[i], cs[i, ins], color="0.35", lw=0.8, alpha=0.75)
            ax.plot(xx[~ins] - nt[i], cs[i, ~ins], color=col, lw=1.0, alpha=0.85)
        ax.axvline(0, color="k", lw=1.0)
        ax.axhline(1 / 3, color="0.3", ls=":", lw=1.0)
        ax.set_xlim(-5.5, 5.0)
        ax.set_ylim(0, 1)
        ax.set_xlabel(r"$(n_B-n_\mathrm{TOV})/n_0$", fontsize=13)
        ax.set_ylabel(r"$c_s^2$", fontsize=13)
        ax.text(0.03, 0.97, lab, transform=ax.transAxes, ha="left", va="top", fontsize=12, color=col,
                fontweight="bold", bbox=dict(fc="white", ec="0.8", alpha=0.9, boxstyle="round,pad=0.3"))
        ax.text(0.98, 0.03, L_, transform=ax.transAxes, ha="right", va="bottom", fontsize=16, fontweight="bold")
        ax.grid(alpha=0.3)
    ax = ax_c
    for rows, col, mk, lab, up, dx, z in ((mech_gp, C_GP, "s", "Gaussian-process prior", False, 0.012, 5),
                                          (mech_ours, C_THIS, "o", "diffusion prior", True, -0.012, 6)):
        ctr = np.array([0.5 * (r[0] + min(r[1], 1.0)) for r in rows]) + dx
        ratio = np.array([r[3] for r in rows])
        share = np.array([r[2] for r in rows])
        ok = np.isfinite(ratio)
        ax.plot(ctr[ok], ratio[ok], color=col, lw=1.6, zorder=z - 1)
        ax.scatter(ctr[ok], ratio[ok], s=40 + 900 * share[ok], color=col, marker=mk, alpha=0.75, label=lab,
                   edgecolor="k", lw=0.6, zorder=z)
        for c_, r_, s_ in zip(ctr[ok], ratio[ok], share[ok]):
            yl = r_ * (1.30 if up else 0.70)
            if 0.88 < yl < 1.14:                       # keep labels off the reference line at 1
                yl = r_ * (1.42 if up else 0.60)
            ax.text(c_, yl, f"{100 * s_:.0f}%", ha="center", va="center", fontsize=9.5, color=col)
    ax.axhline(1.0, color="k", lw=1.0, ls="--")
    ax.set_yscale("log")
    ax.set_ylim(0.13, 3.0)
    ax.set_xlim(0, 1)
    ax.set_yticks([0.2, 0.5, 1, 2])
    ax.set_yticklabels(["0.2", "0.5", "1", "2"])
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.text(0.99, 1.07, "gains weight", ha="right", va="bottom", fontsize=10, color="0.35")
    ax.text(0.99, 0.93, "loses weight", ha="right", va="top", fontsize=10, color="0.35")
    ax.set_xlabel(r"mean $c_s^2$ between $n_\mathrm{TOV}$ and $n_\mathrm{TOV}+1.5\,n_0$", fontsize=12)
    ax.set_ylabel(r"weight with pQCD at ($n_\mathrm{TOV}+$ about $1.5\,n_0$)," + "\n" + r"relative to pQCD at $n_\mathrm{TOV}$",
                  fontsize=12)
    h, l = ax.get_legend_handles_labels()
    leg = ax.legend(h[::-1], l[::-1], loc="lower left", fontsize=10.5, frameon=True, markerscale=0.5)
    leg.get_frame().set_edgecolor("0.8")
    ax.text(0.98, 0.95, "c", transform=ax.transAxes, ha="right", va="top", fontsize=16, fontweight="bold")
    ax.grid(alpha=0.3)
    # ---- d: c_s^2 at n_TOV against where pQCD is imposed
    ax = ax_d
    gx = [p[0] for p in gp_pts]
    gm = [p[1] for p in gp_pts]
    gl = [p[1] - p[2] for p in gp_pts]
    gu = [p[3] - p[1] for p in gp_pts]
    ax.errorbar(gx, gm, yerr=[gl, gu], fmt="s-", color=C_GP, ms=6, lw=1.6, capsize=2.5, mec="k", mew=0.5)
    ax.errorbar([p[0] for p in ours_pts], [p[1] for p in ours_pts],
                yerr=[[p[1] - p[2] for p in ours_pts], [p[3] - p[1] for p in ours_pts]],
                fmt="o-", color=C_THIS, ms=6, lw=1.8, capsize=2.5, mec="k", mew=0.5)
    ax.errorbar([-1.0], [gp_astro[0]], yerr=[[gp_astro[0] - gp_astro[1]], [gp_astro[2] - gp_astro[0]]],
                fmt="s", color=C_GP, ms=6, lw=1.6, capsize=2.5, mfc="white")
    ax.errorbar([-1.2], [ours_astro[0]], yerr=[[ours_astro[0] - ours_astro[1]], [ours_astro[2] - ours_astro[0]]],
                fmt="o", color=C_THIS, ms=6, lw=1.8, capsize=2.5, mfc="white")
    ax.axvline(-0.55, color="0.6", lw=0.9)
    ax.axhline(1 / 3, color="0.3", ls=":", lw=1.0)
    ax.text(-1.1, 0.03, "astro\nonly", ha="center", va="bottom", fontsize=10, color="0.3")
    ax.set_xlim(-1.6, 4.9); ax.set_ylim(0, 0.95)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel(r"$\Delta n/n_0$, pQCD imposed at $n_\mathrm{TOV}+\Delta n$", fontsize=12)
    ax.set_ylabel(r"$c_s^2(n_\mathrm{TOV})$", fontsize=13)
    ax.text(0.98, 0.95, "d", transform=ax.transAxes, ha="right", va="top", fontsize=16, fontweight="bold")
    ax.grid(alpha=0.3)
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"  Continuation figure saved to {save_path}")
    return fig, (ax_a, ax_b, ax_c, ax_d)
