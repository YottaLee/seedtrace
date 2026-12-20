"""Multi-pass PRNG sequence matcher (ordered, rounded, trend-residual, and order-free)."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import os
import time
from typing import Callable, Sequence

import numpy as np

from scipy.special import gammaln

from seedtrace.index.store import FingerprintIndex
from seedtrace.match.cloud2d import scan_raster_2d_cloud
from seedtrace.match.stats import (
    classify_confidence_tier,
    evaluate_affine_fit,
    evaluate_second_diff_fit,
    infer_decimal_places,
    inspect_sequence_quality,
)
from seedtrace.models import ExtractedSeries, StreamSpec, TargetScanResult, VerifiedHit
from seedtrace.streams.engines import generate_stream

ENGINE_PRIORITY: dict[str, int] = {
    "numpy_mt19937": 0,
    "numpy_pcg64": 1,
    "py_random": 2,
    "r_mt19937": 3,
    "matlab_mt19937": 4,
    "stata_mt64": 5,
    "stata_kiss32": 6,
    "spss_mcg": 7,
    "excel_vba": 8,
    "excel_atp": 9,
    "minstd_lcg": 10,
}


def _ols_params(y: np.ndarray, z: np.ndarray) -> tuple[float, float, float]:
    """Fast closed-form OLS fit y ~ a + b*z returning (a, b, rmse)."""
    ym = float(np.mean(y))
    zm = float(np.mean(z))
    dy = y - ym
    dz = z - zm
    ss_z = float(np.dot(dz, dz))
    if ss_z <= 1e-24:
        return ym, 0.0, float("inf")
    b = float(np.dot(dy, dz)) / ss_z
    a = ym - b * zm
    resid = y - (a + b * z)
    rmse = math.sqrt(float(np.dot(resid, resid)) / max(1, y.shape[0]))
    return a, b, rmse


def _grow_aligned_block(
    y: np.ndarray,
    z_full: np.ndarray,
    anchor_obs: int,
    anchor_stream: int,
    quant_step: float,
) -> tuple[int, int]:
    """Grow a contiguous aligned block around (anchor_obs, anchor_stream) along diagonal."""
    n_obs = int(y.shape[0])
    n_str = int(z_full.shape[0])
    diag = anchor_stream - anchor_obs

    max_left = max(0, -diag)
    max_right = min(n_obs, n_str - diag)
    if max_right - max_left < 6:
        return anchor_obs, 0

    # Fast check: does the entire overlapping span already fit cleanly?
    y_all = y[max_left:max_right]
    z_all = z_full[max_left + diag : max_right + diag]
    y_std = float(np.std(y_all))
    if y_std > 1e-15:
        _, _, full_rmse = _ols_params(y_all, z_all)
        if full_rmse <= max(0.025 * y_std, quant_step):
            return max_left, max_right - max_left

    # Otherwise grow outward from the 4-point anchor so outlier endpoints (e.g., plot legend dots) are excluded
    left = max(max_left, min(anchor_obs, max_right - 4))
    right = min(max_right, left + 4)
    if right - left < 4:
        return anchor_obs, 0

    a, b, core_rmse = _ols_params(y[left:right], z_full[left + diag : right + diag])
    if abs(b) <= 1e-20:
        return anchor_obs, 0

    core_signal_std = max(
        abs(b) * float(np.std(z_full[left + diag : right + diag])),
        float(np.std(y[left:right])),
        1e-12,
    )
    tol = max(1e-7 * core_signal_std, 6.0 * core_rmse, 0.045 * core_signal_std, 1.5 * quant_step)

    refit_checkpoints = {8, 16, 32, 64, 128, 256, 512}
    improved = True
    while improved:
        improved = False
        while left > max_left:
            yi = float(y[left - 1])
            zi = float(z_full[left - 1 + diag])
            if abs(yi - (a + b * zi)) <= tol:
                left -= 1
                improved = True
                span = right - left
                if span in refit_checkpoints:
                    a, b, cur_rmse = _ols_params(
                        y[left:right], z_full[left + diag : right + diag]
                    )
                    seg_std = max(float(np.std(y[left:right])), 1e-12)
                    tol = max(1e-8 * seg_std, 5.0 * cur_rmse, 1.25 * quant_step)
            else:
                break

        while right < max_right:
            yi = float(y[right])
            zi = float(z_full[right + diag])
            if abs(yi - (a + b * zi)) <= tol:
                right += 1
                improved = True
                span = right - left
                if span in refit_checkpoints:
                    a, b, cur_rmse = _ols_params(
                        y[left:right], z_full[left + diag : right + diag]
                    )
                    seg_std = max(float(np.std(y[left:right])), 1e-12)
                    tol = max(1e-8 * seg_std, 5.0 * cur_rmse, 1.25 * quant_step)
            else:
                break

    return left, right - left


def _build_hit(
    series: ExtractedSeries,
    spec: StreamSpec,
    seed: int,
    match_mode: str,
    stream_offset: int,
    obs_start: int,
    obs_count: int,
    y_sub: np.ndarray,
    z_sub: np.ndarray,
    fit: dict[str, float],
    trend_alpha: float | None = None,
    trend_beta: float | None = None,
    x_sub: np.ndarray | None = None,
) -> VerifiedHit:
    raw_offset = stream_offset * spec.raw_stride + spec.raw_phase
    intercept = fit["intercept"]
    scale = fit["scale"]
    if trend_alpha is not None and trend_beta is not None and x_sub is not None:
        total_intercept = trend_alpha + intercept
        recon = total_intercept + trend_beta * x_sub + scale * z_sub
        orig_y = series.values[obs_start : obs_start + obs_count]
    else:
        total_intercept = intercept
        recon = total_intercept + scale * z_sub
        orig_y = y_sub

    preview_n = min(8, obs_count)
    return VerifiedHit(
        series_id=series.series_id,
        source_path=series.source_path,
        format_type=series.format_type,
        locator=series.locator,
        stream_id=spec.stream_id,
        engine=spec.engine,
        distribution=spec.distribution,
        stride_mode=spec.stride_mode,
        seed=seed,
        match_mode=match_mode,
        stream_offset=stream_offset,
        raw_draw_offset=raw_offset,
        raw_draw_stride=spec.raw_stride,
        obs_start=obs_start,
        obs_count=obs_count,
        intercept=float(total_intercept),
        scale=float(scale),
        pearson_r=float(fit["pearson_r"]),
        rel_rmse=float(fit["rel_rmse"]),
        max_abs_err=float(fit["max_abs_err"]),
        raw_bits=float(fit["raw_bits"]),
        penalty_bits=float(fit["penalty_bits"]),
        net_bits=float(fit["net_bits"]),
        fwer_bound=float(fit["fwer_bound"]),
        confidence_tier=classify_confidence_tier(float(fit["net_bits"])),
        trend_slope=float(trend_beta) if trend_beta is not None else None,
        paired_locator=series.paired_locator if trend_beta is not None else None,
        observed_sample=[round(float(v), 8) for v in orig_y[:preview_n]],
        reconstructed_sample=[round(float(v), 8) for v in recon[:preview_n]],
        raw_draw_sample=[round(float(v), 8) for v in z_sub[:preview_n]],
    )


class SeriesScanner:
    """Executes multi-pass PRNG stream detection against a memory-mapped FingerprintIndex."""

    def __init__(
        self,
        index: FingerprintIndex,
        min_net_bits: float = 10.0,
        enable_rounded_pass: bool = True,
        enable_trend_pass: bool = True,
        enable_order_free_pass: bool = True,
        neighborhood_radius: int = 2,
    ) -> None:
        self.index = index
        self.min_net_bits = float(min_net_bits)
        self.enable_rounded_pass = enable_rounded_pass
        self.enable_trend_pass = enable_trend_pass
        self.enable_order_free_pass = enable_order_free_pass
        self.neighborhood_radius = neighborhood_radius

    def _verify_diagonal_candidates(
        self,
        series: ExtractedSeries,
        target_y: np.ndarray,
        candidates: list[tuple[int, int, int, int]],
        match_mode: str,
        search_hypotheses: float,
        dec_places: int | None,
        extra_dof: int = 0,
        trend_alpha: float | None = None,
        trend_beta: float | None = None,
    ) -> list[VerifiedHit]:
        step_dec = infer_decimal_places(np.diff(target_y)) if target_y.shape[0] >= 4 else None
        eff_dec = (
            step_dec
            if dec_places is None
            else (min(dec_places, step_dec) if step_dec is not None else dec_places)
        )
        quant_step = 0.0 if eff_dec is None else 0.55 * (10.0 ** (-eff_dec))
        seen_diags: set[tuple[int, int]] = set()
        found: list[VerifiedHit] = []
        n_obs = int(target_y.shape[0])

        pref_T = self.index.get_prefix_T(min(864, self.index.stream_length))
        pref_pre_cols = int(pref_T.shape[0])

        for row_idx, anchor_stream, anchor_obs, _votes in candidates:
            diag = anchor_stream - anchor_obs
            key = (row_idx, diag)
            if key in seen_diags:
                continue
            seen_diags.add(key)

            if min(n_obs, self.index.stream_length - diag) - max(0, -diag) < 6:
                continue

            # Fast float32 pre-screen on the matched 4-point anchor itself (avoids adjacent outlier pollution)
            pre_left = max(0, -diag, anchor_obs)
            pre_right = min(n_obs, self.index.stream_length - diag, anchor_obs + 4)
            s_end = pre_right + diag
            if pre_right - pre_left >= 4 and s_end <= pref_pre_cols:
                y_pre = target_y[pre_left:pre_right]
                z_pre = pref_T[pre_left + diag : s_end, row_idx].astype(np.float64)
                sy = float(np.std(y_pre))
                sz = float(np.std(z_pre))
                if sy <= 1e-14 or sz <= 1e-14:
                    continue
                r_pre = abs(float(np.dot(y_pre - np.mean(y_pre), z_pre - np.mean(z_pre)))) / (
                    (pre_right - pre_left) * sy * sz
                )
                if r_pre < 0.78:
                    continue

            spec, seed = self.index.row_to_spec_seed(row_idx)
            needed_len = diag + n_obs + 4
            if needed_len < 6:
                continue
            z_full = generate_stream(spec, seed, needed_len)
            if pre_right - pre_left >= 4 and s_end > pref_pre_cols:
                y_pre = target_y[pre_left:pre_right]
                z_pre = z_full[pre_left + diag : s_end]
                sy = float(np.std(y_pre))
                sz = float(np.std(z_pre))
                if sy <= 1e-14 or sz <= 1e-14:
                    continue
                r_pre = abs(float(np.dot(y_pre - np.mean(y_pre), z_pre - np.mean(z_pre)))) / (
                    (pre_right - pre_left) * sy * sz
                )
                if r_pre < 0.78:
                    continue

            obs_start, obs_count = _grow_aligned_block(
                target_y, z_full, anchor_obs, anchor_stream, quant_step
            )
            if obs_count < 6:
                continue

            stream_start = obs_start + diag
            y_sub = target_y[obs_start : obs_start + obs_count]
            z_sub = z_full[stream_start : stream_start + obs_count]

            eff_trend_alpha = trend_alpha
            eff_trend_beta = trend_beta
            x_sub: np.ndarray | None = None
            if trend_beta is not None and series.paired_values is not None:
                # Joint 3-parameter OLS (y ~ a + beta*x + scale*z) removes sample-cov(x, z) leakage
                raw_y_sub = series.values[obs_start : obs_start + obs_count]
                x_sub = series.paired_values[obs_start : obs_start + obs_count]
                design = np.column_stack([np.ones(obs_count), x_sub, z_sub])
                coeffs, _, _, _ = np.linalg.lstsq(design, raw_y_sub, rcond=None)
                eff_trend_alpha = 0.0
                eff_trend_beta = float(coeffs[1])
                y_sub = raw_y_sub - eff_trend_beta * x_sub

            fit = evaluate_affine_fit(
                y_sub,
                z_sub,
                decimal_places=eff_dec,
                search_hypotheses=search_hypotheses,
                extra_dof_used=extra_dof,
                is_order_free=False,
            )

            # Bridge isolated edited/clipped outliers (e.g., capped clinical bounds or rounded +1 tweaks)
            if trend_beta is None and obs_count >= 8:
                max_l = max(0, -diag)
                max_r = min(n_obs, needed_len - diag)
                if max_r - max_l >= obs_count + 3:
                    a_c, b_c, rmse_c = _ols_params(y_sub, z_sub)
                    z_std_c = max(float(np.std(z_sub)), 1e-12)
                    inlier_tol = max(
                        3.5 * rmse_c,
                        1.55 * quant_step,
                        0.035 * abs(b_c) * z_std_c,
                    )
                    y_span = target_y[max_l:max_r]
                    z_span = z_full[max_l + diag : max_r + diag]
                    mask = np.abs(y_span - (a_c + b_c * z_span)) <= inlier_tol
                    if int(np.sum(mask)) >= obs_count + 2:
                        a_r, b_r, rmse_r = _ols_params(y_span[mask], z_span[mask])
                        tol_r = max(inlier_tol, 3.2 * rmse_r)
                        mask = np.abs(y_span - (a_r + b_r * z_span)) <= tol_r
                    in_idx = np.flatnonzero(mask)
                    if in_idx.shape[0] >= obs_count + 2:
                        b_left = int(in_idx[0])
                        b_right = int(in_idx[-1]) + 1
                        ext_len = b_right - b_left
                        sub_mask = mask[b_left:b_right]
                        k_in = int(np.sum(sub_mask))
                        if ext_len > obs_count and k_in >= max(
                            obs_count + 2, int(math.ceil(0.75 * ext_len))
                        ):
                            fit_in = evaluate_affine_fit(
                                y_span[b_left:b_right][sub_mask],
                                z_span[b_left:b_right][sub_mask],
                                decimal_places=eff_dec,
                                search_hypotheses=search_hypotheses,
                                extra_dof_used=extra_dof,
                                is_order_free=False,
                            )
                            if fit_in is not None:
                                comb_bits = float(
                                    gammaln(ext_len + 1)
                                    - gammaln(k_in + 1)
                                    - gammaln(ext_len - k_in + 1)
                                ) / math.log(2.0)
                                adj_raw = max(0.0, fit_in["raw_bits"] - comb_bits)
                                adj_net = adj_raw - fit_in["penalty_bits"]
                                prev_net = fit["net_bits"] if fit is not None else -1e9
                                if adj_net > prev_net and adj_net >= 4.0:
                                    fit_in = dict(fit_in)
                                    fit_in["raw_bits"] = adj_raw
                                    fit_in["net_bits"] = adj_net
                                    fit_in["fwer_bound"] = min(
                                        1.0, 2.0 ** (-max(-50.0, adj_net))
                                    )
                                    obs_start = max_l + b_left
                                    obs_count = ext_len
                                    stream_start = obs_start + diag
                                    y_sub = target_y[obs_start : obs_start + obs_count]
                                    z_sub = z_full[stream_start : stream_start + obs_count]
                                    fit = fit_in

            if fit is None or fit["net_bits"] < 4.0:
                continue

            found.append(
                _build_hit(
                    series=series,
                    spec=spec,
                    seed=seed,
                    match_mode=match_mode,
                    stream_offset=stream_start,
                    obs_start=obs_start,
                    obs_count=obs_count,
                    y_sub=y_sub,
                    z_sub=z_sub,
                    fit=fit,
                    trend_alpha=eff_trend_alpha,
                    trend_beta=eff_trend_beta,
                    x_sub=x_sub,
                )
            )
        return found

    def _verify_trend_candidates(
        self,
        series: ExtractedSeries,
        x_cov: np.ndarray,
        poly_degree: int,
        candidates: list[tuple[int, int, int, int]],
        search_hypotheses: float,
        dec_places: int | None,
    ) -> list[VerifiedHit]:
        """Verify trend+noise candidates via joint OLS: y ~ b0 + b1*x [+ b2*x^2] + scale*z."""
        raw_y = np.asarray(series.values, dtype=np.float64)
        n_obs = int(raw_y.shape[0])
        if n_obs < 8:
            return []

        x_mean = float(np.mean(x_cov))
        x_std = max(float(np.std(x_cov)), 1e-12)
        x_norm = (x_cov - x_mean) / x_std

        seen_diags: set[tuple[int, int]] = set()
        found: list[VerifiedHit] = []

        for row_idx, anchor_stream, anchor_obs, _votes in candidates:
            diag = anchor_stream - anchor_obs
            if (row_idx, diag) in seen_diags:
                continue
            seen_diags.add((row_idx, diag))

            obs_left = max(0, -diag)
            obs_right = min(n_obs, self.index.stream_length - diag)
            obs_count = obs_right - obs_left
            if obs_count < 8:
                continue

            spec, seed = self.index.row_to_spec_seed(row_idx)
            stream_start = obs_left + diag
            z_full = generate_stream(spec, seed, stream_start + obs_count)
            z_sub = z_full[stream_start : stream_start + obs_count]
            y_sub = raw_y[obs_left:obs_right]
            x_sub_raw = x_cov[obs_left:obs_right]
            xn = x_norm[obs_left:obs_right]

            if poly_degree == 1:
                design = np.column_stack([np.ones(obs_count), x_sub_raw, z_sub])
                coeffs, _, _, _ = np.linalg.lstsq(design, y_sub, rcond=None)
                trend_part = float(coeffs[1]) * x_sub_raw
                reported_slope = float(coeffs[1])
                extra_dof = 1
            else:
                design = np.column_stack([np.ones(obs_count), xn, xn * xn, z_sub])
                coeffs, _, _, _ = np.linalg.lstsq(design, y_sub, rcond=None)
                trend_part = float(coeffs[1]) * xn + float(coeffs[2]) * (xn * xn)
                reported_slope = float(coeffs[1]) / x_std
                extra_dof = 2

            y_detrended = y_sub - trend_part
            fit = evaluate_affine_fit(
                y_detrended,
                z_sub,
                decimal_places=dec_places,
                search_hypotheses=search_hypotheses,
                extra_dof_used=extra_dof,
                is_order_free=False,
            )
            if fit is None or fit["net_bits"] < 4.0:
                continue

            # Build hit with exact joint reconstruction preview
            recon_full = fit["intercept"] + trend_part + fit["scale"] * z_sub
            hit = _build_hit(
                series=series,
                spec=spec,
                seed=seed,
                match_mode="linear_trend_residual",
                stream_offset=stream_start,
                obs_start=obs_left,
                obs_count=obs_count,
                y_sub=y_detrended,
                z_sub=z_sub,
                fit=fit,
                trend_alpha=0.0,
                trend_beta=reported_slope,
                x_sub=x_sub_raw,
            )
            preview_n = min(8, obs_count)
            hit.observed_sample = [round(float(v), 8) for v in y_sub[:preview_n]]
            hit.reconstructed_sample = [round(float(v), 8) for v in recon_full[:preview_n]]
            found.append(hit)

        return found

    def _correlation_scan_candidates(
        self,
        target_y: np.ndarray,
        max_small_offset: int = 32,
        min_abs_r: float = 0.86,
        max_candidates: int = 32,
    ) -> list[tuple[int, int, int, int]]:
        """Single-SGEMM BLAS correlation scan across common stream offsets using O(1) prefix cumstats."""
        n_obs = int(target_y.shape[0])
        win = min(n_obs, 48, self.index.stream_length)
        if win < 6:
            return []

        anchor_slices: list[tuple[int, np.ndarray]] = [(0, target_y[:win].astype(np.float32))]
        if n_obs >= win + 12:
            anchor_slices.append((n_obs - win, target_y[n_obs - win :].astype(np.float32)))

        valid_anchors: list[int] = []
        y_cols: list[np.ndarray] = []
        for anchor_obs, y_win in anchor_slices:
            y_centered = y_win - float(np.mean(y_win))
            y_norm = float(np.linalg.norm(y_centered))
            if y_norm > 1e-12:
                valid_anchors.append(anchor_obs)
                y_cols.append((y_centered / y_norm).astype(np.float32))
        if not y_cols:
            return []
        y_mat = np.column_stack(y_cols)  # (win, K), zero-mean unit-L2 columns
        k_anc = int(y_mat.shape[1])

        offsets_to_check: list[int] = list(
            range(0, min(max_small_offset, self.index.stream_length - win + 1))
        )
        seen_offs = set(offsets_to_check)
        for step_base in {n_obs, win, 50, 100}:
            for mult in range(1, 9):
                off = mult * step_base
                if off + win <= self.index.stream_length and off not in seen_offs:
                    offsets_to_check.append(off)
                    seen_offs.add(off)

        pref_T = self.index.get_prefix_T(864)
        p_cols = int(pref_T.shape[0])
        y_mat_T = np.ascontiguousarray(y_mat.T, dtype=np.float32)  # (K, win) C-contiguous

        # Bounded 256-slot LRU cache of exact centered sum-of-squares `(off, win) -> ss_vec` (332 KB each)
        ss_cache: dict[tuple[int, int], np.ndarray] = getattr(self.index, "_corr_ss_cache", {})
        if not hasattr(self.index, "_corr_ss_cache"):
            setattr(self.index, "_corr_ss_cache", ss_cache)

        def _get_ss_vec(off: int) -> np.ndarray:
            ck = (off, win)
            ss_v = ss_cache.get(ck)
            if ss_v is None:
                blk = pref_T[off : off + win, :]
                mu = np.mean(blk, axis=0)
                ss_v = np.maximum(
                    np.sum(blk * blk, axis=0) - np.float32(win) * (mu * mu),
                    np.float32(0.0),
                )
                if len(ss_cache) >= 256:
                    ss_cache.pop(next(iter(ss_cache)))
                ss_cache[ck] = ss_v
            return ss_v

        dense_offs = [off for off in offsets_to_check if off < max_small_offset and off + win <= p_cols]
        sparse_offs = [off for off in offsets_to_check if off >= max_small_offset and off + win <= p_cols]
        far_offs = [off for off in offsets_to_check if off + win > p_cols]

        scored: list[tuple[float, int, int, int]] = []
        eff_min_r = max(
            min_abs_r,
            0.965 if win <= 7 else (0.915 if win <= 10 else min_abs_r),
        )
        r2_thresh = np.float32(eff_min_r * eff_min_r)

        def _collect_exact_hits(dots_kr: np.ndarray, off: int) -> None:
            ss_v = _get_ss_vec(off)
            if k_anc == 1:
                d0 = dots_kr[0]
                hit_r = np.flatnonzero((ss_v > np.float32(1e-18)) & ((d0 * d0) >= r2_thresh * ss_v))
                if hit_r.shape[0] == 0:
                    return
                corrs = np.abs(d0[hit_r]) / np.sqrt(ss_v[hit_r])
                if hit_r.shape[0] > max_candidates:
                    top_i = np.argpartition(corrs, -max_candidates)[-max_candidates:]
                    hit_r = hit_r[top_i]
                    corrs = corrs[top_i]
                anc0 = valid_anchors[0]
                for r_val, r_idx in zip(corrs.tolist(), hit_r.tolist()):
                    scored.append((float(r_val), int(r_idx), off, anc0))
            else:
                hit_k, hit_r = np.nonzero(
                    (ss_v[None, :] > np.float32(1e-18))
                    & ((dots_kr * dots_kr) >= r2_thresh * ss_v[None, :])
                )
                if hit_r.shape[0] == 0:
                    return
                corrs = np.abs(dots_kr[hit_k, hit_r]) / np.sqrt(ss_v[hit_r])
                if hit_r.shape[0] > max_candidates:
                    top_i = np.argpartition(corrs, -max_candidates)[-max_candidates:]
                    hit_k = hit_k[top_i]
                    hit_r = hit_r[top_i]
                    corrs = corrs[top_i]
                for r_val, k_idx, r_idx in zip(corrs.tolist(), hit_k.tolist(), hit_r.tolist()):
                    scored.append((float(r_val), int(r_idx), off, valid_anchors[k_idx]))

        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            # 1. Single zero-copy SGEMM over dense 0..31 prefix slab (~26 MB contiguous)
            if dense_offs:
                max_d_end = max(off + win for off in dense_offs)
                n_d = len(dense_offs)
                y_dense_T = np.zeros((n_d * k_anc, max_d_end), dtype=np.float32)
                for m_i, off in enumerate(dense_offs):
                    y_dense_T[m_i * k_anc : (m_i + 1) * k_anc, off : off + win] = y_mat_T
                dots_dense = (y_dense_T @ pref_T[:max_d_end, :]).reshape(
                    n_d, k_anc, self.index.num_rows
                )
                for m_i, off in enumerate(dense_offs):
                    _collect_exact_hits(dots_dense[m_i], off)

            # 2. Zero-copy contiguous SGEMM per sparse landmark offset (each slice is C-contiguous 15 MB)
            for off in sparse_offs:
                blk_sp_T = pref_T[off : off + win, :]
                _collect_exact_hits(y_mat_T @ blk_sp_T, off)

            # 3. Rare far-offset fallback (only when n_obs > 102, legacy full streams exist, and prefix had no >=0.92 match)
            if (
                far_offs
                and getattr(self.index, "_legacy_streams_mm", None) is not None
                and (not scored or max(s[0] for s in scored) < 0.92)
            ):
                streams = self.index.streams
                loose_far = float(min_abs_r * 0.12 * math.sqrt(win))
                for off in far_offs[:4]:
                    block = streams[:, off : off + win]
                    dots = np.abs(block @ y_mat)
                    cand_rows = np.flatnonzero(np.max(dots, axis=1) >= loose_far)
                    if cand_rows.shape[0] == 0:
                        continue
                    sub_blk = np.asarray(block[cand_rows], dtype=np.float32)
                    sub_cent = sub_blk - np.mean(sub_blk, axis=1, keepdims=True)
                    sub_norms = np.linalg.norm(sub_cent, axis=1)
                    good_mask = sub_norms > 1e-12
                    if not np.any(good_mask):
                        continue
                    safe_n = np.where(good_mask, sub_norms, 1.0)[:, None]
                    sub_corrs = dots[cand_rows] / safe_n
                    hit_local, hit_k = np.nonzero(good_mask[:, None] & (sub_corrs >= min_abs_r))
                    for loc_i, k_idx in zip(hit_local.tolist(), hit_k.tolist()):
                        scored.append(
                            (
                                float(sub_corrs[loc_i, k_idx]),
                                int(cand_rows[loc_i]),
                                off,
                                valid_anchors[k_idx],
                            )
                        )

        scored.sort(key=lambda item: -item[0])
        return [(r_idx, off, anchor_obs, 1) for _score, r_idx, off, anchor_obs in scored[:max_candidates]]

    def _smooth_second_diff_pass(
        self,
        series: ExtractedSeries,
        target_y: np.ndarray,
        search_hypotheses: float,
    ) -> list[VerifiedHit]:
        """Detect PRNG noise added onto an unknown smooth physical curve via stride-16 18-bit Δ² sign lookup."""
        n_obs = int(target_y.shape[0])
        stream_len = self.index.stream_length
        if n_obs < 48 or stream_len < 64:
            return []

        var_y = float(np.var(target_y))
        if var_y <= 1e-24:
            return []
        d2y = np.diff(target_y, n=2)
        m_d2 = int(d2y.shape[0])
        var_d2 = float(np.var(d2y))
        # White noise has Var(Δ²z) = 6*Var(z); only run on genuinely smooth curves with small HF ripple
        hf_ratio = var_d2 / (6.0 * var_y)
        if not (1e-13 <= hf_ratio <= 0.15):
            return []

        sign_cands = self.index.query_diff2_sign_candidates(d2y, max_candidates=20)
        if not sign_cands:
            return []

        seen_diags: set[tuple[int, int]] = set()
        found: list[VerifiedHit] = []
        eff_hyp = search_hypotheses * 2.0

        for row_idx, stream_anchor, obs_anchor, _votes in sign_cands:
            diag = stream_anchor - obs_anchor
            if (row_idx, diag) in seen_diags:
                continue
            seen_diags.add((row_idx, diag))

            d2_left = max(0, -diag)
            if min(m_d2, stream_len - diag) - d2_left < 30:
                continue
            spec, seed = self.index.row_to_spec_seed(row_idx)
            needed_len = diag + m_d2 + 4
            if needed_len <= 32:
                continue
            z_full = generate_stream(spec, seed, needed_len)
            d2z_full = np.diff(z_full, n=2)

            d2_start, d2_count = _grow_aligned_block(
                d2y, d2z_full, obs_anchor, stream_anchor, quant_step=0.0
            )
            if d2_count < 30:
                # Also try the full overlapping span (local curvature spikes can interrupt point-by-point growth)
                d2_right = min(m_d2, int(d2z_full.shape[0]) - diag)
                if d2_right - d2_left >= 30:
                    d2_start = d2_left
                    d2_count = d2_right - d2_left
                else:
                    continue
            else:
                # Check if full overlapping span yields even stronger Bartlett-adjusted evidence
                d2_right = min(m_d2, int(d2z_full.shape[0]) - diag)
                if d2_right - d2_left > d2_count:
                    fit_full = evaluate_second_diff_fit(
                        d2y[d2_left:d2_right],
                        d2z_full[d2_left + diag : d2_right + diag],
                        search_hypotheses=eff_hyp,
                    )
                    fit_seg = evaluate_second_diff_fit(
                        d2y[d2_start : d2_start + d2_count],
                        d2z_full[d2_start + diag : d2_start + d2_count + diag],
                        search_hypotheses=eff_hyp,
                    )
                    if fit_full is not None and (
                        fit_seg is None or fit_full["net_bits"] >= fit_seg["net_bits"]
                    ):
                        d2_start = d2_left
                        d2_count = d2_right - d2_left

            d2y_sub = d2y[d2_start : d2_start + d2_count]
            stream_start = d2_start + diag
            d2z_sub = d2z_full[stream_start : stream_start + d2_count]
            fit = evaluate_second_diff_fit(d2y_sub, d2z_sub, search_hypotheses=eff_hyp)
            if fit is None or fit["net_bits"] < self.min_net_bits:
                continue

            obs_count_pts = d2_count + 2
            z_pts = z_full[stream_start : stream_start + obs_count_pts]
            preview_n = min(8, d2_count)
            recon_d2 = fit["intercept"] + fit["scale"] * d2z_sub[:preview_n]
            raw_off = stream_start * spec.raw_stride + spec.raw_phase

            found.append(
                VerifiedHit(
                    series_id=series.series_id,
                    source_path=series.source_path,
                    format_type=series.format_type,
                    locator=series.locator,
                    stream_id=spec.stream_id,
                    engine=spec.engine,
                    distribution=spec.distribution,
                    stride_mode=spec.stride_mode,
                    seed=seed,
                    match_mode="smooth_curve_noise",
                    stream_offset=stream_start,
                    raw_draw_offset=raw_off,
                    raw_draw_stride=spec.raw_stride,
                    obs_start=d2_start,
                    obs_count=obs_count_pts,
                    intercept=fit["intercept"],
                    scale=fit["scale"],
                    pearson_r=fit["pearson_r"],
                    rel_rmse=fit["rel_rmse"],
                    max_abs_err=fit["max_abs_err"],
                    raw_bits=fit["raw_bits"],
                    penalty_bits=fit["penalty_bits"],
                    net_bits=fit["net_bits"],
                    fwer_bound=fit["fwer_bound"],
                    confidence_tier=classify_confidence_tier(fit["net_bits"]),
                    observed_sample=[round(float(v), 8) for v in d2y_sub[:preview_n]],
                    reconstructed_sample=[round(float(v), 8) for v in recon_d2],
                    raw_draw_sample=[round(float(v), 8) for v in z_pts[: min(8, obs_count_pts)]],
                )
            )
        return found

    def _order_free_sorted_pass(
        self,
        series: ExtractedSeries,
        target_y: np.ndarray,
        dec_places: int | None,
        search_hypotheses: float,
    ) -> list[VerifiedHit]:
        """Match sorted quantiles against sorted stream blocks, deducting log2(n!) bits."""
        n = int(target_y.shape[0])
        if n < 12 or n > self.index.stream_length:
            return []

        y_sorted = np.sort(target_y)
        # Build segments to test: full sorted array, plus dominant cluster if a large jump splits a bimodal mixture
        segments: list[tuple[int, np.ndarray]] = [(0, y_sorted)]
        if 15 <= n <= 80:
            gaps = np.diff(y_sorted)
            split_idx = int(np.argmax(gaps)) + 1
            median_gap = max(float(np.median(gaps)), 1e-12)
            if float(gaps[split_idx - 1]) >= 4.0 * median_gap:
                if n - split_idx >= max(12, int(0.70 * n)):
                    segments.append((split_idx, y_sorted[split_idx:]))
                elif split_idx >= max(12, int(0.70 * n)):
                    segments.append((0, y_sorted[:split_idx]))

        found: list[VerifiedHit] = []
        for seg_start, y_seg in segments:
            m = int(y_seg.shape[0])
            if m < 12 or m > self.index.stream_length:
                continue
            y_f32 = y_seg.astype(np.float32)
            yc = y_f32 - float(np.mean(y_f32))
            yn = float(np.linalg.norm(yc))
            if yn <= 1e-12:
                continue
            y_unit = yc / yn
            y_unit_rev = y_unit[::-1].copy()

            candidate_offsets = [0]
            if 2 * m <= self.index.stream_length:
                candidate_offsets.append(m)
            if n != m and n + m <= self.index.stream_length:
                candidate_offsets.append(n)

            raw_hits: list[tuple[float, int, int, bool]] = []
            pref_T = self.index.get_prefix_T(864)
            p_cols = int(pref_T.shape[0])
            y_pair = np.column_stack([y_unit, y_unit_rev])  # (m, 2) C-contiguous

            # Bounded 6-slot LRU cache of C-contiguous row-sorted unit blocks `(off, m) -> (unit_sorted, valid_mask)`
            sorted_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = getattr(
                self.index, "_sorted_unit_cache", {}
            )
            if not hasattr(self.index, "_sorted_unit_cache"):
                setattr(self.index, "_sorted_unit_cache", sorted_cache)

            for off in candidate_offsets:
                cache_key = (off, m)
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    if m <= 128 and cache_key in sorted_cache:
                        unit_blk, valid_m = sorted_cache[cache_key]
                        corrs_2 = unit_blk @ y_pair
                        best_pos = np.flatnonzero(valid_m & (corrs_2[:, 0] >= 0.996))
                        for r_idx in best_pos.tolist():
                            raw_hits.append((float(corrs_2[r_idx, 0]), r_idx, off, False))
                        best_neg = np.flatnonzero(valid_m & (np.abs(corrs_2[:, 1]) >= 0.996))
                        for r_idx in best_neg.tolist():
                            raw_hits.append((float(abs(corrs_2[r_idx, 1])), r_idx, off, True))
                        continue

                    if off + m <= p_cols:
                        # Transpose contiguous (m, num_rows) slice into C-contiguous (num_rows, m) before row-sorting
                        src_c = np.ascontiguousarray(pref_T[off : off + m, :].T, dtype=np.float32)
                    else:
                        src_c = np.ascontiguousarray(self.index.streams[:, off : off + m], dtype=np.float32)

                    block = np.sort(src_c, axis=1)
                    centered = block - np.mean(block, axis=1, keepdims=True)
                    norms = np.linalg.norm(centered, axis=1)
                    valid_m = norms > np.float32(1e-12)
                    safe_norms = np.where(valid_m, norms, np.float32(1.0))[:, None]

                    if m <= 128:
                        unit_blk = np.ascontiguousarray(centered / safe_norms, dtype=np.float32)
                        if len(sorted_cache) >= 6:
                            sorted_cache.pop(next(iter(sorted_cache)))
                        sorted_cache[cache_key] = (unit_blk, valid_m)
                        corrs_2 = unit_blk @ y_pair
                    else:
                        corrs_2 = (centered @ y_pair) / safe_norms

                best_pos = np.flatnonzero(valid_m & (corrs_2[:, 0] >= 0.996))
                for r_idx in best_pos.tolist():
                    raw_hits.append((float(corrs_2[r_idx, 0]), r_idx, off, False))

                best_neg = np.flatnonzero(valid_m & (np.abs(corrs_2[:, 1]) >= 0.996))
                for r_idx in best_neg.tolist():
                    raw_hits.append((float(abs(corrs_2[r_idx, 1])), r_idx, off, True))

            raw_hits.sort(key=lambda item: -item[0])
            seen: set[tuple[int, int]] = set()
            seg_hyp = search_hypotheses * (1.0 if m == n else float(n))
            for _corr, row_idx, off, reverse_z in raw_hits[:24]:
                if (row_idx, off) in seen:
                    continue
                seen.add((row_idx, off))
                spec, seed = self.index.row_to_spec_seed(row_idx)
                z_full = generate_stream(spec, seed, off + m)
                z_sorted = np.sort(z_full[off : off + m])
                if reverse_z:
                    z_sorted = z_sorted[::-1]

                fit = evaluate_affine_fit(
                    y_seg,
                    z_sorted,
                    decimal_places=dec_places,
                    search_hypotheses=seg_hyp,
                    is_order_free=True,
                )
                if fit is None or fit["net_bits"] < 4.0:
                    continue

                found.append(
                    _build_hit(
                        series=series,
                        spec=spec,
                        seed=seed,
                        match_mode="order_free_sorted",
                        stream_offset=off,
                        obs_start=seg_start,
                        obs_count=m,
                        y_sub=y_seg,
                        z_sub=z_sorted,
                        fit=fit,
                    )
                )
            if found and max(h.net_bits for h in found) >= self.min_net_bits:
                break
        return found

    def scan_series(
        self,
        series: ExtractedSeries,
        corpus_series_count: int = 1,
    ) -> list[VerifiedHit]:
        """Run all applicable matching passes on a single ExtractedSeries."""
        if series.kind == "raster_cloud_2d":
            cloud_hits = scan_raster_2d_cloud(
                series=series,
                index=self.index,
                corpus_series_count=corpus_series_count,
            )
            # Also check 1D left-to-right exact ordered pass for 1D index plots saved as raster images
            if (
                not cloud_hits
                and series.paired_values is not None
                and series.values.shape[0] >= 16
            ):
                order_u = np.argsort(series.values)
                v_lr = -series.paired_values[order_u]
                lr_usable, lr_sorted, _ = inspect_sequence_quality(v_lr)
                if lr_usable and not lr_sorted:
                    lr_cands = self.index.query_diagonal_candidates(
                        v_lr, radius=max(2, self.neighborhood_radius), max_candidates=24
                    )
                    lr_series = ExtractedSeries(
                        series_id=series.series_id,
                        source_path=series.source_path,
                        format_type=series.format_type,
                        kind="scatter_y",
                        locator=f"{series.locator} [left-to-right ordered]",
                        values=v_lr,
                    )
                    base_hyp = (
                        self.index.search_space_windows
                        * max(1, v_lr.shape[0] - 4)
                        * max(1, corpus_series_count)
                    )
                    cloud_hits.extend(
                        self._verify_diagonal_candidates(
                            series=lr_series,
                            target_y=v_lr,
                            candidates=lr_cands,
                            match_mode="exact_ordered",
                            search_hypotheses=base_hyp,
                            dec_places=None,
                        )
                    )
            return _deduplicate_series_hits(cloud_hits)

        y = np.asarray(series.values, dtype=np.float64)
        usable, is_strictly_sorted, reason = inspect_sequence_quality(y)
        has_valid_pair = (
            series.paired_values is not None
            and series.paired_values.shape == y.shape
            and y.shape[0] >= 6
            and np.all(np.isfinite(y))
            and np.all(np.isfinite(series.paired_values))
        )
        # Allow smooth monotonic series to enter trend-residual detrending if paired with x
        if not usable and not (reason == "smooth_monotonic_axis" and has_valid_pair):
            return []

        dec_places = infer_decimal_places(y, series.decimal_places)
        base_hypotheses = (
            self.index.search_space_windows
            * max(1, y.shape[0] - 4)
            * max(1, corpus_series_count)
        )

        candidates_found: list[VerifiedHit] = []

        if usable and not is_strictly_sorted:
            # Pass 1: 4-point affine-invariant ratio lookup + diagonal block growth
            diag_cands = self.index.query_diagonal_candidates(
                y, radius=self.neighborhood_radius, max_candidates=64, max_windows=256
            )
            candidates_found.extend(
                self._verify_diagonal_candidates(
                    series=series,
                    target_y=y,
                    candidates=diag_cands,
                    match_mode="exact_ordered",
                    search_hypotheses=base_hypotheses,
                    dec_places=dec_places,
                )
            )

            best_bits = max((h.net_bits for h in candidates_found), default=-1e9)

            # Pass 1b: Wide-radius CSR strip lookup for quantized micro-ripples (e.g., 0.001-pt PDF vector tails)
            if (
                best_bits < self.min_net_bits
                and y.shape[0] >= 16
                and self.neighborhood_radius < 8
            ):
                wide_cands = self.index.query_diagonal_candidates(
                    y, radius=8, max_candidates=48, max_windows=96
                )
                candidates_found.extend(
                    self._verify_diagonal_candidates(
                        series=series,
                        target_y=y,
                        candidates=wide_cands,
                        match_mode="exact_ordered",
                        search_hypotheses=base_hypotheses,
                        dec_places=dec_places,
                    )
                )
                best_bits = max((h.net_bits for h in candidates_found), default=-1e9)

            # Pass 2: Vectorized correlation scan for heavily rounded (0-2 decimals) or short columns / tails
            has_exact_full_hit = best_bits >= self.min_net_bits and any(
                h.obs_count == y.shape[0] and abs(h.pearson_r) >= 0.9999 for h in candidates_found
            )
            if (
                self.enable_rounded_pass
                and not has_exact_full_hit
                and best_bits < max(25.0, self.min_net_bits + 10.0)
                and ((dec_places is not None and dec_places <= 2) or y.shape[0] <= 36)
            ):
                corr_cands = self._correlation_scan_candidates(y)
                candidates_found.extend(
                    self._verify_diagonal_candidates(
                        series=series,
                        target_y=y,
                        candidates=corr_cands,
                        match_mode="rounded_corr",
                        search_hypotheses=base_hypotheses,
                        dec_places=dec_places,
                    )
                )

        best_bits = max((h.net_bits for h in candidates_found), default=-1e9)

        # Pass 3: Polynomial (degree 1 & 2) trend + PRNG noise (y = b0 + b1*x [+ b2*x^2] + scale*z)
        if self.enable_trend_pass and best_bits < self.min_net_bits and has_valid_pair:
            x = np.asarray(series.paired_values, dtype=np.float64)
            x_std = float(np.std(x))
            y_var = float(np.var(y))
            if x_std > 1e-12 and y_var > 1e-24:
                xn = (x - float(np.mean(x))) / x_std
                for deg in (1, 2):
                    if deg == 1:
                        basis = np.column_stack([np.ones(y.shape[0]), xn])
                    else:
                        if y.shape[0] < 12:
                            continue
                        basis = np.column_stack([np.ones(y.shape[0]), xn, xn * xn])
                    p_coeffs, _, _, _ = np.linalg.lstsq(basis, y, rcond=None)
                    resid = y - basis @ p_coeffs
                    r_xy_sq = 1.0 - float(np.var(resid)) / y_var
                    if not (0.05 <= r_xy_sq < 1.0 - 1e-13):
                        continue
                    r_usable, r_sorted, _ = inspect_sequence_quality(resid)
                    if not (r_usable and not r_sorted):
                        continue

                    trend_cands = self.index.query_diagonal_candidates(
                        resid,
                        radius=max(2, self.neighborhood_radius),
                        max_candidates=32,
                        max_windows=192,
                    )
                    if self.enable_rounded_pass and (
                        (dec_places is not None and dec_places <= 2) or y.shape[0] <= 48
                    ):
                        trend_cands.extend(
                            self._correlation_scan_candidates(resid, min_abs_r=0.78)
                        )
                    trend_hits = self._verify_trend_candidates(
                        series=series,
                        x_cov=x,
                        poly_degree=deg,
                        candidates=trend_cands,
                        search_hypotheses=base_hypotheses * (2.0 * deg),
                        dec_places=dec_places,
                    )
                    candidates_found.extend(trend_hits)
                    if max((h.net_bits for h in trend_hits), default=-1e9) >= self.min_net_bits:
                        break

        best_bits = max((h.net_bits for h in candidates_found), default=-1e9)
        # Pass 4: Smooth physical curve + point-to-point PRNG noise via Δ² high-pass correlation
        if (
            self.enable_trend_pass
            and usable
            and not is_strictly_sorted
            and best_bits < self.min_net_bits
            and y.shape[0] >= 48
        ):
            candidates_found.extend(
                self._smooth_second_diff_pass(
                    series=series,
                    target_y=y,
                    search_hypotheses=base_hypotheses,
                )
            )

        best_bits = max((h.net_bits for h in candidates_found), default=-1e9)
        # Pass 5: Order-free quantile matching for sorted columns or short unordered mixtures
        if (
            usable
            and (
                (is_strictly_sorted and y.shape[0] <= 512)
                or (self.enable_order_free_pass and 12 <= y.shape[0] <= 96)
            )
            and best_bits < self.min_net_bits
        ):
            candidates_found.extend(
                self._order_free_sorted_pass(
                    series=series,
                    target_y=y,
                    dec_places=dec_places,
                    search_hypotheses=base_hypotheses,
                )
            )

        return _deduplicate_series_hits(candidates_found)

    def scan_collection(
        self,
        target_path: str,
        files_scanned: int,
        series_list: Sequence[ExtractedSeries],
        auto_threshold: bool = True,
        workers: int = 1,
        progress_callback: Callable[[int, int, str, int], None] | None = None,
    ) -> TargetScanResult:
        """Scan a collection of extracted series, fuse 2D sibling hits, and filter by threshold."""
        t0 = time.perf_counter()
        usable_count = sum(
            1
            for s in series_list
            if s.kind == "raster_cloud_2d" or inspect_sequence_quality(s.values)[0]
        )
        effective_threshold = self.min_net_bits
        # Note: corpus_series_count is already folded into penalty_bits inside scan_series,
        # so FWER across the entire batch stays <= 2^(-effective_threshold).
        corpus_mult = max(1, usable_count) if auto_threshold else 1

        eff_workers = (
            max(1, os.cpu_count() or 1)
            if (workers is not None and workers <= 0)
            else max(1, int(workers or 1))
        )

        all_found: list[VerifiedHit] = []
        total_s = len(series_list)
        hits_above_so_far = 0

        if eff_workers <= 1 or usable_count < 8 or total_s < 8:
            for s_idx, s in enumerate(series_list, 1):
                if progress_callback is not None:
                    progress_callback(s_idx, total_s, s.locator, hits_above_so_far)
                s_hits = self.scan_series(s, corpus_series_count=corpus_mult)
                for h in s_hits:
                    if h.net_bits >= effective_threshold:
                        hits_above_so_far += 1
                all_found.extend(s_hits)
        else:
            # Ensure lazy v1 caches (if any) exist on disk so read-only worker mmaps attach immediately
            self.index.get_prefix_T()
            if self.enable_trend_pass:
                self.index._ensure_diff2_index()

            target_chunks = eff_workers * 6
            chunk_sz = max(1, min(6, (total_s + target_chunks - 1) // target_chunks))
            chunks: list[tuple[int, list[ExtractedSeries], int]] = []
            for c_i, start_i in enumerate(range(0, total_s, chunk_sz)):
                chunks.append((c_i, list(series_list[start_i : start_i + chunk_sz]), corpus_mult))

            ordered_hits: list[list[VerifiedHit]] = [[] for _ in range(len(chunks))]
            done_series = 0
            init_args = (
                str(self.index.index_dir),
                self.min_net_bits,
                self.enable_rounded_pass,
                self.enable_trend_pass,
                self.enable_order_free_pass,
                self.neighborhood_radius,
            )
            with ProcessPoolExecutor(
                max_workers=min(eff_workers, len(chunks)),
                initializer=_init_series_scan_worker,
                initargs=init_args,
            ) as pool:
                fut_map = {pool.submit(_scan_series_chunk_worker, ch): ch for ch in chunks}
                for fut in as_completed(fut_map):
                    c_i, c_hits, last_loc, c_len = fut.result()
                    ordered_hits[c_i] = c_hits
                    done_series += c_len
                    for h in c_hits:
                        if h.net_bits >= effective_threshold:
                            hits_above_so_far += 1
                    if progress_callback is not None:
                        progress_callback(done_series, total_s, last_loc, hits_above_so_far)

            for c_hits in ordered_hits:
                all_found.extend(c_hits)

        _annotate_2d_sibling_hits(all_found, series_list)

        above: list[VerifiedHit] = []
        below: list[VerifiedHit] = []
        for h in all_found:
            if h.net_bits >= effective_threshold:
                above.append(h)
            else:
                below.append(h)

        above.sort(key=lambda h: -h.net_bits)
        below.sort(key=lambda h: -h.net_bits)

        return TargetScanResult(
            target_path=target_path,
            files_scanned=files_scanned,
            series_extracted=len(series_list),
            series_tested=usable_count,
            threshold_bits=effective_threshold,
            elapsed_sec=time.perf_counter() - t0,
            hits=above,
            subthreshold_hits=below[:50],
        )


def _deduplicate_series_hits(hits: list[VerifiedHit]) -> list[VerifiedHit]:
    """Keep the strongest canonical hit for each overlapping observed span on a series."""
    if len(hits) <= 1:
        return hits

    # Sort by descending net_bits, then canonical engine priority, then smaller raw_draw_offset
    ranked = sorted(
        hits,
        key=lambda h: (
            -round(h.net_bits, 4),
            ENGINE_PRIORITY.get(h.engine, 99),
            0 if h.stride_mode == "contiguous" else 1,
            h.raw_draw_offset,
        ),
    )

    kept: list[VerifiedHit] = []
    for cand in ranked:
        c_start = cand.obs_start
        c_end = cand.obs_start + cand.obs_count
        overlaps = False
        for prev in kept:
            p_start = prev.obs_start
            p_end = prev.obs_start + prev.obs_count
            inter = max(0, min(c_end, p_end) - max(c_start, p_start))
            if inter >= 0.5 * min(cand.obs_count, prev.obs_count):
                overlaps = True
                break
        if not overlaps:
            kept.append(cand)
    return kept


def _annotate_2d_sibling_hits(
    hits: list[VerifiedHit],
    series_list: Sequence[ExtractedSeries],
) -> None:
    """Link sibling X/Y or adjacent-column hits that share the same (source, group, engine, seed)."""
    group_by_sid = {s.series_id: s.group_key for s in series_list}
    buckets: dict[tuple[str, str, str, int], list[VerifiedHit]] = defaultdict(list)
    for h in hits:
        gkey = group_by_sid.get(h.series_id)
        if gkey:
            buckets[(h.source_path, gkey, h.engine, h.seed)].append(h)

    for group_hits in buckets.values():
        distinct_series = {h.series_id: h for h in group_hits}
        if len(distinct_series) >= 2:
            items = list(distinct_series.values())
            for i, hi in enumerate(items):
                partners = [hj.locator for j, hj in enumerate(items) if j != i]
                hi.paired_2d_partner = "; ".join(partners[:2])


_WORKER_SCANNER: SeriesScanner | None = None


def _init_series_scan_worker(
    index_dir_str: str,
    min_net_bits: float,
    enable_rounded_pass: bool,
    enable_trend_pass: bool,
    enable_order_free_pass: bool,
    neighborhood_radius: int,
) -> None:
    """Attach worker process to OS-shared read-only mmap FingerprintIndex (zero RAM copy)."""
    global _WORKER_SCANNER
    idx = FingerprintIndex(index_dir_str)
    _WORKER_SCANNER = SeriesScanner(
        index=idx,
        min_net_bits=min_net_bits,
        enable_rounded_pass=enable_rounded_pass,
        enable_trend_pass=enable_trend_pass,
        enable_order_free_pass=enable_order_free_pass,
        neighborhood_radius=neighborhood_radius,
    )


def _scan_series_chunk_worker(
    task: tuple[int, list[ExtractedSeries], int]
) -> tuple[int, list[VerifiedHit], str, int]:
    chunk_idx, chunk_series, corpus_mult = task
    assert _WORKER_SCANNER is not None
    found: list[VerifiedHit] = []
    for s in chunk_series:
        found.extend(_WORKER_SCANNER.scan_series(s, corpus_series_count=corpus_mult))
    last_loc = chunk_series[-1].locator if chunk_series else ""
    return chunk_idx, found, last_loc, len(chunk_series)
