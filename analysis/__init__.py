"""
analysis -- post-hoc derived quantities from EOS sampling posteriors.

Operates on the dict produced by eos_sampling.run_sampling (loaded from
a .pt or held in memory).  Reuses the validated Heun integrator, the
TOV stable-branch logic, and the weighted-quantile utility from
eos_sampling.reweighting; adds new derived quantities (P, eps, gamma,
Delta, d_c), the symmetry-energy slope L, fiducial-mass NS quantities,
a phase-transition flag, the shape statistics of the c_s^2 profiles
(decline inside the star, same-height test, continuation above n_TOV,
onset density), the loaders of the comparison ensembles, and matching
plots.

Authors: J. Yu. Panteleeva, H. Alharazin
"""

from .diagnostics import (
    compute_P_eps_ensemble,
    compute_diagnostics,
    fiducial_NS_quantities,
    print_fiducial_table,
    phase_transition_diagnostic,
    symmetric_matter_baseline,
    compute_L_per_sample_textmethod,
    compute_L_from_S2_samples,
    odds,
    kish,
    weights_from_log,
    bf_with_ci,
    norm,
    window_stats,
    beyond,
    same_height,
    boot,
    continuation,
    mechanism,
    step_features,
    onset_events,
    bf_shape,
    SHAPE_N_MIN,
    SHAPE_N_END,
    DECLINE_STRONG,
    DECLINE_NONE,
    CONTINUATION_WINDOW,
    JUMP_STEP,
    JUMP_EDGE,
)

from .plots import (
    plot_M_R_band,
    merge_pulsar_legend,
    add_shared_diagnostics_legend,
)

from .comparisons import (
    load_annala_ensemble,
    load_annala_interpolation_ensemble,
    compute_external_band,
    compute_external_M_R_band,
    load_gp,
    load_training,
    jx,
    CHI2_99,
)
