"""Order-free 2D point-cloud registration and Binomial evidence scoring for raster scatter plots."""

from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from scipy.special import betainc, gammaln

from seedtrace.index.store import FingerprintIndex
from seedtrace.match.stats import classify_confidence_tier
from seedtrace.models import ExtractedSeries, StreamSpec, VerifiedHit
from seedtrace.streams.engines import generate_stream

_LN2 = math.log(2.0)

# Common plot sample sizes tested alongside detected marker count K
_STANDARD_CLOUD_SIZES: tuple[int, ...] = (
    20, 25, 30, 32, 35, 40, 45, 50, 60, 64, 70, 75, 80, 90, 100,
    120, 125, 128, 140, 150, 160, 180, 200, 250, 300, 400, 500,
)


def _binomial_tail_bits(n_trials: int, k_hits: int, p0: float) -> float:
    """Exact -log2(P(Binomial(n_trials, p0) >= k_hits)) without float64 underflow."""
    if k_hits <= 0 or n_trials <= 0 or p0 >= 1.0:
        return 0.0
    if k_hits > n_trials:
        return 0.0
    p0_c = max(1e-15, min(0.999999, float(p0)))
    if k_hits <= n_trials * p0_c:
        return 0.0

    prob = float(betainc(float(k_hits), float(n_trials - k_hits + 1), p0_c))
    if prob > 1e-285:
        return max(0.0, -math.log2(prob))

    # Exact log-sum of Binomial upper tail terms in log2 space when betainc underflows 1e-308
    log_p = math.log(p0_c)
    log_q = math.log1p(-p0_c)
    lg_n = float(gammaln(n_trials + 1))
    terms: list[float] = []
    for j in range(k_hits, n_trials + 1):
        lt = lg_n - float(gammaln(j + 1)) - float(gammaln(n_trials - j + 1)) + j * log_p + (n_trials - j) * log_q
        terms.append(lt)
    max_lt = max(terms)
    log_prob = max_lt + math.log(sum(math.exp(t - max_lt) for t in terms))
    return max(0.0, -log_prob / _LN2)


def _build_l1_proximity_lut(
    u_obs: np.ndarray,
    v_obs_flipped: np.ndarray,
    grid_n: int = 32,
) -> np.ndarray:
    """Build a 32x32 L1-cache proximity LUT normalized by outer [P1, P99] / min-max box."""
    u_lo, u_hi = float(np.percentile(u_obs, 1)), float(np.percentile(u_obs, 99))
    v_lo, v_hi = float(np.percentile(v_obs_flipped, 1)), float(np.percentile(v_obs_flipped, 99))
    u_span = max(u_hi - u_lo, 1e-9)
    v_span = max(v_hi - v_lo, 1e-9)
    u_mid = 0.5 * (u_lo + u_hi)
    v_mid = 0.5 * (v_lo + v_hi)

    un = (u_obs - u_mid) / (1.22 * u_span) + 0.5
    vn = (v_obs_flipped - v_mid) / (1.22 * v_span) + 0.5

    occ = np.zeros((grid_n, grid_n), dtype=bool)
    ix = np.clip(np.floor(un * grid_n).astype(np.int32), 0, grid_n - 1)
    iy = np.clip(np.floor(vn * grid_n).astype(np.int32), 0, grid_n - 1)
    occ[ix, iy] = True

    dist_cells = distance_transform_edt(~occ)
    lut_2d = np.exp(-0.5 * (dist_cells / 1.5) ** 2).astype(np.float32)
    return lut_2d.ravel()


def _exact_minmax_T(
    contig_T: np.ndarray,
    b_min16: np.ndarray,
    b_max16: np.ndarray,
    off: int,
    m: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact `(1, n_contig)` min and max over `[off : off + m]` in O(m/16) via 16-draw summary blocks."""
    end = off + m
    n_blk_avail = int(b_min16.shape[0])
    b0 = (off + 15) >> 4
    b1 = min(end >> 4, n_blk_avail)
    if b0 >= b1:
        sl = contig_T[off:end, :]
        return sl.min(axis=0, keepdims=True), sl.max(axis=0, keepdims=True)
    lo = b_min16[b0:b1, :].min(axis=0)
    hi = b_max16[b0:b1, :].max(axis=0)
    if off < (b0 << 4):
        head = contig_T[off : (b0 << 4), :]
        lo = np.minimum(lo, head.min(axis=0))
        hi = np.maximum(hi, head.max(axis=0))
    if (b1 << 4) < end:
        tail = contig_T[(b1 << 4) : end, :]
        lo = np.minimum(lo, tail.min(axis=0))
        hi = np.maximum(hi, tail.max(axis=0))
    return lo[None, :], hi[None, :]


def _verify_2d_alignment(
    u_obs: np.ndarray,
    v_obs: np.ndarray,
    zx: np.ndarray,
    zy: np.ndarray,
    flip_y: bool = True,
    obs_stats: tuple[float, float, float, float, np.ndarray] | None = None,
) -> dict[str, float] | None:
    """Align `(zx, zy)` to pixel cloud `(u_obs, v_obs)` via outer-box init + Trimmed-ICP + 1-to-1 Binomial test."""
    k_det = int(u_obs.shape[0])
    m_tmpl = int(zx.shape[0])
    if k_det < 12 or m_tmpl < 12:
        return None

    if obs_stats is not None:
        w_span, h_span, u_center, v_center, obs_norm = obs_stats
    else:
        u_p02, u_p98 = float(np.percentile(u_obs, 2)), float(np.percentile(u_obs, 98))
        v_p02, v_p98 = float(np.percentile(v_obs, 2)), float(np.percentile(v_obs, 98))
        w_span = u_p98 - u_p02
        h_span = v_p98 - v_p02
        if w_span < 20.0 or h_span < 20.0:
            return None
        u_center = 0.5 * (u_p02 + u_p98)
        v_center = 0.5 * (v_p02 + v_p98)
        obs_norm = np.column_stack([u_obs / w_span, v_obs / h_span])

    zx_p02, zx_p98 = float(np.percentile(zx, 2)), float(np.percentile(zx, 98))
    zy_p02, zy_p98 = float(np.percentile(zy, 2)), float(np.percentile(zy, 98))
    zx_span = zx_p98 - zx_p02
    zy_span = zy_p98 - zy_p02
    if zx_span <= 1e-12 or zy_span <= 1e-12:
        return None

    # Outer [P2, P98] box initialization is invariant to dense-core marker occlusion!
    bx_base = w_span / zx_span
    by_base = (-h_span / zy_span) if flip_y else (h_span / zy_span)
    zx_center = 0.5 * (zx_p02 + zx_p98)
    zy_center = 0.5 * (zy_p02 + zy_p98)

    best_icp: tuple[int, float, float, float, float] | None = None
    # Try outer-box scale (1.0) and slight shrink (0.86) in case 1-2 marginal text specks widened P2..P98
    for s_factor in (1.0, 0.86):
        bx = bx_base * s_factor
        by = by_base * s_factor
        ax = u_center - bx * zx_center
        ay = v_center - by * zy_center
        ok_run = True
        for rad_rel in (0.11, 0.05, 0.022):
            pred_u = ax + bx * zx
            pred_v = ay + by * zy
            tmpl_norm = np.column_stack([pred_u / w_span, pred_v / h_span])
            tree = cKDTree(tmpl_norm)
            dists, nn_idx = tree.query(obs_norm, k=1)
            inliers = dists <= rad_rel
            n_in = int(np.sum(inliers))
            if n_in < 8:
                ok_run = False
                break
            zx_in = zx[nn_idx[inliers]]
            zy_in = zy[nn_idx[inliers]]
            u_in = u_obs[inliers]
            v_in = v_obs[inliers]
            vx = float(np.var(zx_in))
            vy = float(np.var(zy_in))
            if vx <= 1e-14 or vy <= 1e-14:
                ok_run = False
                break
            bx = float(np.dot(u_in - np.mean(u_in), zx_in - np.mean(zx_in))) / (n_in * vx)
            ax = float(np.mean(u_in)) - bx * float(np.mean(zx_in))
            by = float(np.dot(v_in - np.mean(v_in), zy_in - np.mean(zy_in))) / (n_in * vy)
            ay = float(np.mean(v_in)) - by * float(np.mean(zy_in))
            # Prevent 2D-to-1D rank collapse onto flat curves/lines during ICP
            x_ratio = abs(bx) * zx_span / w_span
            y_ratio = abs(by) * zy_span / h_span
            if not (0.45 <= x_ratio <= 2.25 and 0.45 <= y_ratio <= 2.25):
                ok_run = False
                break
        if ok_run:
            pred_u = ax + bx * zx
            pred_v = ay + by * zy
            tree = cKDTree(np.column_stack([pred_u / w_span, pred_v / h_span]))
            d_check, _ = tree.query(obs_norm, k=1)
            cnt15 = int(np.sum(d_check <= 0.015))
            if best_icp is None or cnt15 > best_icp[0]:
                best_icp = (cnt15, ax, bx, ay, by)

    if best_icp is None:
        return None
    _, ax, bx, ay, by = best_icp

    # Final strict 1-to-1 greedy nearest-neighbor matching across two tight tolerances
    pred_u = ax + bx * zx
    pred_v = ay + by * zy
    tmpl_norm = np.column_stack([pred_u / w_span, pred_v / h_span])
    diff_u = (u_obs[:, None] - pred_u[None, :]) / w_span
    diff_v = (v_obs[:, None] - pred_v[None, :]) / h_span
    dist_mat = np.hypot(diff_u, diff_v)

    best_raw_bits = 0.0
    best_inliers = 0
    best_rmse = 1.0

    # Peak 2D density factor (3.0x covers max 2D Gaussian center density relative to 96% box area)
    for eps_rel in (0.013, 0.0085):
        pairs_o, pairs_t = np.nonzero(dist_mat <= eps_rel)
        if pairs_o.size < 8:
            continue
        pair_dists = dist_mat[pairs_o, pairs_t]
        order = np.argsort(pair_dists)
        used_obs: set[int] = set()
        used_tmpl: set[int] = set()
        matched_dists: list[float] = []
        for idx_p in order:
            oi = int(pairs_o[idx_p])
            ti = int(pairs_t[idx_p])
            if oi not in used_obs and ti not in used_tmpl:
                used_obs.add(oi)
                used_tmpl.add(ti)
                matched_dists.append(float(pair_dists[idx_p]))

        k_1to1 = len(matched_dists)
        if k_1to1 < 8:
            continue

        p0 = min(0.92, 3.0 * m_tmpl * math.pi * (eps_rel * eps_rel))
        # Deduct 3 matched points (6 scalar degrees of freedom >= 4 affine params ax, bx, ay, by)
        bits = _binomial_tail_bits(max(1, k_det - 3), max(0, k_1to1 - 3), p0)
        if bits > best_raw_bits:
            best_raw_bits = bits
            best_inliers = k_1to1
            best_rmse = math.sqrt(float(np.mean(np.square(matched_dists))))

    if best_raw_bits <= 0.0:
        return None

    return {
        "ax": ax,
        "bx": bx,
        "ay": ay,
        "by": by,
        "inliers": float(best_inliers),
        "rel_rmse": best_rmse,
        "raw_bits": best_raw_bits,
    }


def scan_raster_2d_cloud(
    series: ExtractedSeries,
    index: FingerprintIndex,
    corpus_series_count: int = 1,
) -> list[VerifiedHit]:
    """Match an unordered 2D raster marker cloud `(values=u, paired_values=v)` against indexed PRNG streams."""
    if series.paired_values is None:
        return []
    u_obs = np.asarray(series.values, dtype=np.float64)
    v_obs = np.asarray(series.paired_values, dtype=np.float64)
    k_det = int(u_obs.shape[0])
    if k_det < 14 or v_obs.shape != u_obs.shape:
        return []

    # Reject 1D degenerate horizontal/vertical strips up-front before touching indexed streams
    u_p02, u_p98 = float(np.percentile(u_obs, 2)), float(np.percentile(u_obs, 98))
    v_p02, v_p98 = float(np.percentile(v_obs, 2)), float(np.percentile(v_obs, 98))
    w_span = u_p98 - u_p02
    h_span = v_p98 - v_p02
    if w_span < 20.0 or h_span < 20.0:
        return []
    obs_stats = (
        w_span,
        h_span,
        0.5 * (u_p02 + u_p98),
        0.5 * (v_p02 + v_p98),
        np.column_stack([u_obs / w_span, v_obs / h_span]),
    )

    min_m = max(14, int(math.floor(0.85 * k_det)))
    max_m = min(index.stream_length // 2, max(k_det + 12, int(math.ceil(2.25 * k_det))))
    cand_ms_set = {m for m in _STANDARD_CLOUD_SIZES if min_m <= m <= max_m}
    cand_ms_set.update({k_det, max(min_m, k_det - 1), min(max_m, k_det + 1), min(max_m, k_det + 2)})
    cand_ms = sorted(m for m in cand_ms_set if 2 * m <= index.stream_length)
    if not cand_ms:
        return []

    fast_cap = int(getattr(index, "prefix_cols", 864))
    has_full_mm = getattr(index, "_legacy_streams_mm", None) is not None
    layouts: list[tuple[int, int, int, str]] = []
    for m in cand_ms:
        for group_off in (0, 2 * m, 3 * m):
            if group_off + 2 * m <= index.stream_length:
                if group_off > 0 and (group_off + 2 * m > fast_cap) and not has_full_mm:
                    continue
                layouts.append((m, group_off, group_off + m, "split"))
    m_inter = min(max(k_det, int(round(1.25 * k_det))), index.stream_length // 2)
    if m_inter >= 14 and (2 * m_inter <= fast_cap or has_full_mm or not layouts):
        layouts.append((m_inter, 0, 0, "interleaved"))
    if not layouts:
        return []

    max_col_needed = max(
        (oy + m) if lmode == "split" else (2 * m) for m, _ox, oy, lmode in layouts
    )
    row_arr, contig_T, b_min16, b_max16 = index.get_contiguous_cloud_T(cols=max_col_needed)
    if row_arr.shape[0] == 0:
        return []
    if contig_T.shape[0] < max_col_needed:
        contig_T = np.ascontiguousarray(index.streams[row_arr, :max_col_needed].T, dtype=np.float32)

    v_flipped = -v_obs
    lut_f32 = _build_l1_proximity_lut(u_obs, v_flipped, grid_n=32)

    n_contig = int(row_arr.shape[0])
    coarse_cap = 24
    scratch_f32 = np.empty((coarse_cap, n_contig), dtype=np.float32)
    cell_u16 = np.empty((coarse_cap, n_contig), dtype=np.uint16)

    # Bounded LRU cache on `index` for image-independent 1D coarse grid indices `(off, m, stride) -> (q_u16, sc, bi)`
    q1d_cache: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = getattr(
        index, "_cloud_q1d_cache", {}
    )
    if not hasattr(index, "_cloud_q1d_cache"):
        setattr(index, "_cloud_q1d_cache", q1d_cache)

    def _get_1d_coarse(off: int, m: int, stride: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ck = (off, m, stride)
        hit = q1d_cache.get(ck)
        if hit is not None:
            return hit
        k_s = min(coarse_cap, m)
        if stride == 1:
            lo, hi = _exact_minmax_T(contig_T, b_min16, b_max16, off, m)
            sub_blk = contig_T[off : off + k_s, :]
        else:
            full_s = contig_T[off : off + stride * m : stride, :]
            lo = full_s.min(axis=0, keepdims=True)
            hi = full_s.max(axis=0, keepdims=True)
            sub_blk = full_s[:k_s, :]
        sc = np.float32(32.0 / 1.12) / np.maximum(hi - lo, np.float32(1e-9))
        bi = np.float32(16.0) - np.float32(0.5) * (lo + hi) * sc
        buf = scratch_f32[:k_s, :]
        np.multiply(sub_blk, sc, out=buf)
        np.add(buf, bi, out=buf)
        np.clip(buf, np.float32(0.0), np.float32(31.0), out=buf)
        q_u16 = buf.astype(np.uint16)
        if len(q1d_cache) >= 96:
            q1d_cache.pop(next(iter(q1d_cache)))
        q1d_cache[ck] = (q_u16, sc, bi)
        return q_u16, sc, bi

    top_Verify: list[tuple[float, int, int, int, int, int, str]] = []
    n_refine = min(64, n_contig)
    k_top = min(5, n_refine)

    for m in cand_ms:
        k_s = min(coarse_cap, m)
        for group_off in (0, 2 * m, 3 * m):
            if group_off + 2 * m > contig_T.shape[0]:
                continue
            ox, oy = group_off, group_off + m
            qx, sc_x, bi_x = _get_1d_coarse(ox, m, 1)
            qy, sc_y, bi_y = _get_1d_coarse(oy, m, 1)

            cb = cell_u16[:k_s, :]
            np.left_shift(qx, np.uint16(5), out=cb)
            np.bitwise_or(cb, qy, out=cb)
            coarse_scores = lut_f32[cb].sum(axis=0)

            if m <= coarse_cap:
                top_local = np.argpartition(coarse_scores, -k_top)[-k_top:]
                inv_m = 1.0 / float(m)
                for loc_i in top_local.tolist():
                    top_Verify.append(
                        (
                            float(coarse_scores[loc_i]) * inv_m,
                            loc_i,
                            int(row_arr[loc_i]),
                            m,
                            ox,
                            oy,
                            "split",
                        )
                    )
            else:
                c_ref = np.argpartition(coarse_scores, -n_refine)[-n_refine:]
                xf = np.clip(
                    contig_T[ox : ox + m, c_ref] * sc_x[:, c_ref] + bi_x[:, c_ref],
                    np.float32(0.0),
                    np.float32(31.0),
                ).astype(np.uint16)
                yf = np.clip(
                    contig_T[oy : oy + m, c_ref] * sc_y[:, c_ref] + bi_y[:, c_ref],
                    np.float32(0.0),
                    np.float32(31.0),
                ).astype(np.uint16)
                full_scores = lut_f32[(xf << np.uint16(5)) | yf].sum(axis=0) / float(m)
                t5 = np.argpartition(full_scores, -k_top)[-k_top:]
                for i5 in t5.tolist():
                    loc_i = int(c_ref[i5])
                    top_Verify.append(
                        (
                            float(full_scores[i5]),
                            loc_i,
                            int(row_arr[loc_i]),
                            m,
                            ox,
                            oy,
                            "split",
                        )
                    )

    if m_inter >= 14 and 2 * m_inter <= contig_T.shape[0]:
        k_si = min(coarse_cap, m_inter)
        qx_i, sc_xi, bi_xi = _get_1d_coarse(0, m_inter, 2)
        qy_i, sc_yi, bi_yi = _get_1d_coarse(1, m_inter, 2)
        cb_i = cell_u16[:k_si, :]
        np.left_shift(qx_i, np.uint16(5), out=cb_i)
        np.bitwise_or(cb_i, qy_i, out=cb_i)
        coarse_i = lut_f32[cb_i].sum(axis=0)
        c_ref_i = np.argpartition(coarse_i, -n_refine)[-n_refine:]
        xf_i = np.clip(
            contig_T[0 : 2 * m_inter : 2, c_ref_i] * sc_xi[:, c_ref_i] + bi_xi[:, c_ref_i],
            np.float32(0.0),
            np.float32(31.0),
        ).astype(np.uint16)
        yf_i = np.clip(
            contig_T[1 : 2 * m_inter : 2, c_ref_i] * sc_yi[:, c_ref_i] + bi_yi[:, c_ref_i],
            np.float32(0.0),
            np.float32(31.0),
        ).astype(np.uint16)
        full_i = lut_f32[(xf_i << np.uint16(5)) | yf_i].sum(axis=0) / float(m_inter)
        t5_i = np.argpartition(full_i, -k_top)[-k_top:]
        for i5 in t5_i.tolist():
            loc_i = int(c_ref_i[i5])
            top_Verify.append(
                (
                    float(full_i[i5]),
                    loc_i,
                    int(row_arr[loc_i]),
                    m_inter,
                    0,
                    0,
                    "interleaved",
                )
            )

    top_Verify.sort(key=lambda item: -item[0])

    hypotheses = float(n_contig * max(1, len(layouts)) * max(1, corpus_series_count))
    penalty_bits = math.log2(max(1.0, hypotheses))

    verified_hits: list[VerifiedHit] = []
    seen_seed_layout: set[tuple[int, int, int, str]] = set()

    for _lut_score, loc_row, row_idx, m, ox, oy, lmode in top_Verify[:80]:
        dedup_key = (row_idx, m, ox, lmode)
        if dedup_key in seen_seed_layout:
            continue

        # Zero-regeneration float32 ICP screening directly from transposed mmap
        if lmode == "split":
            zx_fast = contig_T[ox : ox + m, loc_row].astype(np.float64)
            zy_fast = contig_T[oy : oy + m, loc_row].astype(np.float64)
        else:
            zx_fast = contig_T[0 : 2 * m : 2, loc_row].astype(np.float64)
            zy_fast = contig_T[1 : 2 * m : 2, loc_row].astype(np.float64)

        res_fast = _verify_2d_alignment(
            u_obs, v_obs, zx_fast, zy_fast, flip_y=True, obs_stats=obs_stats
        )
        if res_fast is None or (res_fast["raw_bits"] - penalty_bits) < 3.5:
            continue

        # Confirm passing hit in exact float64 via native engine generator
        spec, seed = index.row_to_spec_seed(row_idx)
        need = (oy + m) if lmode == "split" else (2 * m)
        z_full = generate_stream(spec, seed, need)
        if lmode == "split":
            zx = z_full[ox : ox + m]
            zy = z_full[oy : oy + m]
            rep_spec = spec
            rep_off = ox
        else:
            zx = z_full[0 : 2 * m : 2]
            zy = z_full[1 : 2 * m : 2]
            rep_spec = StreamSpec(spec.engine, spec.distribution, "even")
            rep_off = 0

        res = _verify_2d_alignment(u_obs, v_obs, zx, zy, flip_y=True, obs_stats=obs_stats)
        if res is None:
            continue

        seen_seed_layout.add(dedup_key)
        raw_bits = res["raw_bits"]
        net_bits = raw_bits - penalty_bits
        if net_bits < 4.0:
            continue

        n_inliers = int(res["inliers"])
        fwer = min(1.0, 2.0 ** (-max(-50.0, net_bits)))
        pred_u = res["ax"] + res["bx"] * zx
        preview_n = min(8, m)

        verified_hits.append(
            VerifiedHit(
                series_id=series.series_id,
                source_path=series.source_path,
                format_type=series.format_type,
                locator=f"{series.locator} [matched {n_inliers}/{k_det} markers, template M={m}]",
                stream_id=rep_spec.stream_id,
                engine=rep_spec.engine,
                distribution=rep_spec.distribution,
                stride_mode=rep_spec.stride_mode,
                seed=seed,
                match_mode="paired_2d_cloud",
                stream_offset=rep_off,
                raw_draw_offset=rep_off * rep_spec.raw_stride,
                raw_draw_stride=rep_spec.raw_stride,
                obs_start=0,
                obs_count=m,
                intercept=float(res["ax"]),
                scale=float(res["bx"]),
                pearson_r=round(min(1.0, n_inliers / float(max(1, k_det))), 6),
                rel_rmse=float(res["rel_rmse"]),
                max_abs_err=float(res["rel_rmse"]),
                raw_bits=raw_bits,
                penalty_bits=penalty_bits,
                net_bits=net_bits,
                fwer_bound=fwer,
                confidence_tier=classify_confidence_tier(net_bits),
                paired_2d_partner=f"2D Y-axis offset={oy if lmode == 'split' else 1} (scale_y={res['by']:.4g})",
                observed_sample=[round(float(v), 4) for v in u_obs[:preview_n]],
                reconstructed_sample=[round(float(v), 4) for v in pred_u[:preview_n]],
                raw_draw_sample=[round(float(v), 8) for v in zx[:preview_n]],
            )
        )

    verified_hits.sort(key=lambda h: -h.net_bits)
    return verified_hits[:3]
