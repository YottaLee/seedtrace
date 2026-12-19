"""Information-theoretic significance scoring and degeneracy guards."""

from __future__ import annotations

import math
import numpy as np
from scipy.special import betainc, betaln, gammaln

_LN2 = math.log(2.0)
MAX_BITS_PER_DOF = 24.0


def inspect_sequence_quality(
    values: np.ndarray,
    min_len: int = 6,
) -> tuple[bool, bool, str]:
    """Classify an observed sequence before PRNG matching.

    Returns:
        is_usable: False if sequence is too short, constant, discrete/binary, or a regular grid.
        is_strictly_sorted: True if sequence is monotonic with irregular spacing (route to sorted pass).
        reason: Diagnostic label when not usable.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.shape[0])
    if n < min_len:
        return False, False, "too_short"
    if not np.all(np.isfinite(arr)):
        return False, False, "non_finite"

    val_range = float(np.max(arr) - np.min(arr))
    val_std = float(np.std(arr))
    if val_range <= 1e-12 or val_std <= 1e-12:
        return False, False, "constant"

    # Reject heavily discrete or binary sequences
    uniq = np.unique(np.round(arr / max(val_std, 1e-12), 9))
    min_unique = max(5, min(12, int(math.ceil(0.5 * n))))
    if uniq.shape[0] < min_unique:
        return False, False, "low_cardinality"

    diffs = np.diff(arr)
    # Reject arithmetic progressions, row indices (1, 2, 3...), and evenly spaced axis ticks
    if float(np.std(diffs)) <= 1e-4 * val_range:
        return False, False, "arithmetic_grid"

    # Check if sequence is monotonic (e.g., pre-sorted table column or CDF curve)
    non_decreasing = bool(np.all(diffs >= -1e-12 * val_range))
    non_increasing = bool(np.all(diffs <= 1e-12 * val_range))
    if (non_decreasing or non_increasing) and n >= 8:
        # Irregularly spaced monotonic values can be sorted PRNG outputs, not ordered ones
        mean_step = float(np.mean(np.abs(diffs)))
        if mean_step <= 0.0 or float(np.std(np.abs(diffs))) < 0.15 * mean_step:
            return False, False, "smooth_monotonic_axis"
        return True, True, "sorted_candidate"

    return True, False, "ok"


def infer_decimal_places(values: np.ndarray, hint: int | None = None) -> int | None:
    """Detect decimal rounding precision (0..6 digits, where 0 = whole integers) if not provided."""
    if hint is not None:
        return hint
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape[0] == 0:
        return None
    # Whole-integer rounding (d = 0, step = 1.0) when span >= 4.0 and >= 5 distinct values
    if np.all(np.abs(arr - np.round(arr)) <= 1e-8 * np.maximum(1.0, np.abs(arr))):
        if float(np.max(arr) - np.min(arr)) >= 4.0 and np.unique(np.round(arr)).shape[0] >= 5:
            return 0
    for d in range(1, 7):
        scaled = arr * (10.0**d)
        if np.all(np.abs(scaled - np.round(scaled)) <= 1e-8 * np.maximum(1.0, np.abs(scaled))):
            return d
    return None


def quantization_variance_floor(values: np.ndarray, decimal_places: int | None) -> float:
    """Minimum plausible unexplained variance fraction 1 - r^2 under decimal rounding."""
    d = infer_decimal_places(values, decimal_places)
    if d is None:
        return 1e-30
    var_y = float(np.var(values))
    if var_y <= 1e-24:
        return 1.0
    step = 10.0 ** (-d)
    # Uniform rounding error in [-step/2, +step/2] has variance step^2 / 12;
    # use step^2 / 24 as a conservative lower bound so rounded noise cannot claim float64 bits.
    return max(1e-30, min(0.5, (step * step / 24.0) / var_y))


def beta_tail_bits(u: float, dof: int) -> float:
    """Compute -log2(I_u(dof/2, 1/2)) accurately across [1e-30, 1.0] without underflow."""
    if dof < 2 or u >= 1.0:
        return 0.0
    u_clamped = max(1e-30, float(u))
    a = 0.5 * dof
    b = 0.5
    if u_clamped > 1e-11:
        p = float(betainc(a, b, u_clamped))
        if p > 1e-290:
            return max(0.0, -math.log2(p))
    # Exact small-u asymptotic expansion: I_u(a, 1/2) ~ u^a / (a * B(a, 1/2))
    raw = -a * math.log2(u_clamped) + math.log2(a) + float(betaln(a, b)) / _LN2
    return max(0.0, raw)


def evaluate_affine_fit(
    y: np.ndarray,
    z: np.ndarray,
    decimal_places: int | None,
    search_hypotheses: float,
    extra_dof_used: int = 0,
    is_order_free: bool = False,
) -> dict[str, float] | None:
    """Fit y ~ intercept + scale * z via OLS and compute net bits of forensic evidence."""
    n = int(y.shape[0])
    dof = n - 2 - extra_dof_used
    if dof < 4 or z.shape[0] != n:
        return None

    y_mean = float(np.mean(y))
    z_mean = float(np.mean(z))
    dy = y - y_mean
    dz = z - z_mean

    ss_y = float(np.dot(dy, dy))
    ss_z = float(np.dot(dz, dz))
    if ss_y <= 1e-24 or ss_z <= 1e-24:
        return None

    cov_yz = float(np.dot(dy, dz))
    scale = cov_yz / ss_z
    if abs(scale) <= 1e-20:
        return None
    intercept = y_mean - scale * z_mean

    resid = y - (intercept + scale * z)
    ss_res = float(np.dot(resid, resid))
    pearson_r = max(-1.0, min(1.0, cov_yz / math.sqrt(ss_y * ss_z)))
    rel_rmse = math.sqrt(ss_res / n) / math.sqrt(ss_y / n)
    max_abs_err = float(np.max(np.abs(resid)))

    q_floor = quantization_variance_floor(y, decimal_places)
    u_eff = max(ss_res / ss_y, q_floor, 1e-30)

    raw_bits = min(beta_tail_bits(u_eff, dof), MAX_BITS_PER_DOF * dof)
    if is_order_free:
        # Subtract exact permutation entropy log2(n!) for sorting into the Weyl chamber
        perm_bits = float(gammaln(n + 1)) / _LN2
        raw_bits = max(0.0, raw_bits - perm_bits)

    penalty_bits = math.log2(max(1.0, float(search_hypotheses)))
    net_bits = raw_bits - penalty_bits
    fwer_bound = min(1.0, 2.0 ** (-max(-50.0, net_bits)))

    return {
        "intercept": intercept,
        "scale": scale,
        "pearson_r": pearson_r,
        "rel_rmse": rel_rmse,
        "max_abs_err": max_abs_err,
        "raw_bits": raw_bits,
        "penalty_bits": penalty_bits,
        "net_bits": net_bits,
        "fwer_bound": fwer_bound,
    }


def evaluate_second_diff_fit(
    d2y: np.ndarray,
    d2z: np.ndarray,
    search_hypotheses: float,
) -> dict[str, float] | None:
    """Score high-pass second-difference match d2y ~ scale * d2z with exact Bartlett MA(2) effective DOF.

    For two independent white-noise sequences filtered by [1, -2, 1], sum(rho_k^2) = 1 + 8/9 + 1/18 = 35/18,
    giving effective degrees of freedom floor((18/35) * m) - 2. We additionally verify that all 3 disjoint
    non-overlapping stride-3 sub-sequences (which share zero PRNG draws) exhibit strong correlation of the
    same sign, preventing smooth oscillatory physical curves from producing spurious detections.
    """
    m = int(d2y.shape[0])
    if m < 30 or d2z.shape[0] != m:
        return None

    dof_eff = int(math.floor((18.0 / 35.0) * m)) - 2
    if dof_eff < 12:
        return None

    ym = float(np.mean(d2y))
    zm = float(np.mean(d2z))
    dy = d2y - ym
    dz = d2z - zm
    ss_y = float(np.dot(dy, dy))
    ss_z = float(np.dot(dz, dz))
    if ss_y <= 1e-24 or ss_z <= 1e-24:
        return None

    cov_yz = float(np.dot(dy, dz))
    scale = cov_yz / ss_z
    if abs(scale) <= 1e-20:
        return None
    intercept = ym - scale * zm
    pearson_r = max(-1.0, min(1.0, cov_yz / math.sqrt(ss_y * ss_z)))
    if abs(pearson_r) < 0.85:
        return None

    # Disjoint stride-3 verification: d2[0::3], d2[1::3], d2[2::3] share zero underlying z draws
    sign_r = 1.0 if pearson_r > 0 else -1.0
    phase_bits_sum = 0.0
    for phase in (0, 1, 2):
        py = d2y[phase::3]
        pz = d2z[phase::3]
        if py.shape[0] < 10:
            return None
        py_c = py - float(np.mean(py))
        pz_c = pz - float(np.mean(pz))
        ps_y = float(np.dot(py_c, py_c))
        ps_z = float(np.dot(pz_c, pz_c))
        if ps_y <= 1e-24 or ps_z <= 1e-24:
            return None
        pr = float(np.dot(py_c, pz_c)) / math.sqrt(ps_y * ps_z)
        if pr * sign_r < 0.72:
            return None
        pu = max(1e-30, 1.0 - pr * pr)
        phase_bits_sum += beta_tail_bits(pu, int(py.shape[0]) - 2)

    resid = d2y - (intercept + scale * d2z)
    ss_res = float(np.dot(resid, resid))
    rel_rmse = math.sqrt(ss_res / m) / math.sqrt(ss_y / m)
    max_abs_err = float(np.max(np.abs(resid)))

    u_eff = max(1e-30, ss_res / ss_y)
    bartlett_bits = beta_tail_bits(u_eff, dof_eff)
    # Conservative minimum of Bartlett MA(2) effective-DOF bits and average*3 disjoint independent bits
    raw_bits = min(bartlett_bits, phase_bits_sum, MAX_BITS_PER_DOF * dof_eff)
    penalty_bits = math.log2(max(1.0, float(search_hypotheses)))
    net_bits = raw_bits - penalty_bits
    fwer_bound = min(1.0, 2.0 ** (-max(-50.0, net_bits)))

    return {
        "intercept": intercept,
        "scale": scale,
        "pearson_r": pearson_r,
        "rel_rmse": rel_rmse,
        "max_abs_err": max_abs_err,
        "raw_bits": raw_bits,
        "penalty_bits": penalty_bits,
        "net_bits": net_bits,
        "fwer_bound": fwer_bound,
    }


def classify_confidence_tier(net_bits: float) -> str:
    if net_bits >= 25.0:
        return "high"
    if net_bits >= 14.0:
        return "medium"
    return "low"
