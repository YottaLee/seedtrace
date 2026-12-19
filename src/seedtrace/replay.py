"""Standalone reproduction script generator and side-by-side draw verification tables."""

from __future__ import annotations

import numpy as np

from seedtrace.models import StreamSpec, VerifiedHit
from seedtrace.streams.engines import generate_stream


def reconstruct_hit_draws(hit: VerifiedHit) -> tuple[np.ndarray, np.ndarray]:
    """Regenerate the exact float64 PRNG draws `z` and affine reconstruction `y_hat` for `hit`."""
    spec = StreamSpec(
        engine=hit.engine,
        distribution=hit.distribution,
        stride_mode=hit.stride_mode,
    )
    z_all = generate_stream(spec, hit.seed, hit.stream_offset + hit.obs_count)
    z_sub = z_all[hit.stream_offset : hit.stream_offset + hit.obs_count]
    if hit.match_mode == "order_free_sorted":
        z_sub = np.sort(z_sub)
        if hit.scale < 0:
            # Note: evaluate_affine_fit may fit negative scale against reversed sorted draws
            pass
    y_hat = hit.intercept + hit.scale * z_sub
    return z_sub, y_hat


def format_verification_table(
    hit: VerifiedHit,
    observed_values: np.ndarray | None = None,
    paired_x_values: np.ndarray | None = None,
    max_rows: int = 25,
) -> str:
    """Format a human-readable forensic summary and point-by-point comparison table."""
    spec = StreamSpec(hit.engine, hit.distribution, hit.stride_mode)
    z_all = generate_stream(spec, hit.seed, hit.stream_offset + hit.obs_count)
    z_sub = z_all[hit.stream_offset : hit.stream_offset + hit.obs_count]

    if observed_values is not None and observed_values.shape[0] >= hit.obs_start + hit.obs_count:
        obs = observed_values[hit.obs_start : hit.obs_start + hit.obs_count].copy()
    else:
        obs = np.asarray(hit.observed_sample, dtype=np.float64)

    if hit.match_mode == "smooth_curve_noise":
        if observed_values is not None and len(obs) == hit.obs_count and len(obs) >= 3:
            obs = np.diff(obs, n=2)
        z_sub = np.diff(z_sub, n=2)
    elif hit.match_mode == "order_free_sorted":
        obs = np.sort(obs)
        z_sorted = np.sort(z_sub)
        # Choose orientation matching hit.pearson_r sign
        z_sub = z_sorted[::-1] if hit.pearson_r < 0 and hit.scale > 0 else z_sorted

    n_show = min(max_rows, len(obs), len(z_sub))
    if hit.trend_slope is not None and paired_x_values is not None:
        x_sub = paired_x_values[hit.obs_start : hit.obs_start + hit.obs_count]
        recon = hit.intercept + hit.trend_slope * x_sub[:n_show] + hit.scale * z_sub[:n_show]
    elif hit.trend_slope is not None and len(hit.reconstructed_sample) >= n_show:
        recon = np.asarray(hit.reconstructed_sample[:n_show], dtype=np.float64)
    else:
        recon = hit.intercept + hit.scale * z_sub[:n_show]

    lines: list[str] = [
        f"Source       : {hit.source_path}",
        f"Locator      : {hit.locator}",
        f"PRNG Stream  : {hit.stream_id}  (seed={hit.seed})",
        f"Match Mode   : {hit.match_mode}",
        (
            f"Stream Span  : offset={hit.stream_offset}, count={hit.obs_count} "
            f"(raw_offset={hit.raw_draw_offset}, raw_stride={hit.raw_draw_stride})"
        ),
        f"Observed Span: start={hit.obs_start}, count={hit.obs_count}",
    ]
    if hit.trend_slope is not None:
        lines.append(
            f"Model        : y = {hit.intercept:.8g} + ({hit.trend_slope:.8g})*x + ({hit.scale:.8g})*z"
        )
    else:
        lines.append(f"Affine Model : y = {hit.intercept:.8g} + ({hit.scale:.8g})*z")
    lines.append(
        f"Evidence     : net_bits={hit.net_bits:.2f} (raw={hit.raw_bits:.2f}, "
        f"penalty={hit.penalty_bits:.2f}, FWER<={hit.fwer_bound:.2e}, tier={hit.confidence_tier})"
    )
    lines.append(
        f"Fit Quality  : r={hit.pearson_r:.9f}, rel_rmse={hit.rel_rmse:.3e}, "
        f"max_abs_err={hit.max_abs_err:.3e}"
    )
    if hit.paired_2d_partner:
        lines.append(f"2D Partner   : {hit.paired_2d_partner}")

    lines.append("")
    lines.append(
        f"{'idx':>5} | {'raw_draw (z)':>16} | {'reconstructed':>16} | {'observed':>16} | {'abs_err':>12}"
    )
    lines.append("-" * 77)
    for k in range(n_show):
        zk = float(z_sub[k])
        rk = float(recon[k])
        ok = float(obs[k])
        err = abs(ok - rk)
        lines.append(f"{hit.obs_start + k:5d} | {zk:16.9g} | {rk:16.9g} | {ok:16.9g} | {err:12.3e}")
    if hit.obs_count > n_show:
        lines.append(f"... ({hit.obs_count - n_show} additional matched points omitted)")
    return "\n".join(lines)


def _python_generator_snippet(hit: VerifiedHit, total_raw: int) -> str:
    eng = hit.engine
    dist = hit.distribution
    seed = hit.seed

    if eng == "numpy_mt19937":
        fn = "standard_normal" if dist == "normal" else "random_sample"
        return (
            f"rs = np.random.RandomState({seed})\n"
            f"raw_draws = rs.{fn}({total_raw})"
        )
    if eng == "numpy_pcg64":
        fn = "standard_normal" if dist == "normal" else "random"
        return (
            f"rng = np.random.default_rng({seed})\n"
            f"raw_draws = rng.{fn}({total_raw})"
        )
    if eng == "py_random":
        expr = "rng.gauss(0.0, 1.0)" if dist == "normal" else "rng.random()"
        return (
            "import random\n"
            f"rng = random.Random({seed})\n"
            f"raw_draws = np.array([{expr} for _ in range({total_raw})], dtype=float)"
        )
    if eng == "r_mt19937":
        lines = [
            "# Equivalent in R:",
            f"#   set.seed({seed})",
            f"#   raw_draws <- {'rnorm' if dist == 'normal' else 'runif'}({total_raw})",
            "from numpy.random import MT19937",
            f"s = {seed} & 0xFFFFFFFF",
            "for _ in range(50):",
            "    s = (69069 * s + 1) & 0xFFFFFFFF",
            "buf = np.empty(625, dtype=np.uint32)",
            "for j in range(625):",
            "    s = (69069 * s + 1) & 0xFFFFFFFF",
            "    buf[j] = s",
            "bg = MT19937()",
            'bg.state = {"bit_generator": "MT19937", "state": {"key": buf[1:], "pos": 624}}',
        ]
        if dist == "uniform":
            lines.extend(
                [
                    f"u = bg.random_raw({total_raw}).astype(np.uint32).astype(np.float64) * 2.3283064365386963e-10",
                    "raw_draws = np.where(u <= 0.0, 0.5 * 2.3283064365386963e-10, u)",
                ]
            )
        else:
            lines.extend(
                [
                    "from scipy.special import ndtri",
                    f"u = bg.random_raw({2 * total_raw}).astype(np.uint32).astype(np.float64) * 2.3283064365386963e-10",
                    "u = np.where(u <= 0.0, 0.5 * 2.3283064365386963e-10, u)",
                    "raw_draws = ndtri((np.floor(134217728.0 * u[0::2]) + u[1::2]) / 134217728.0)",
                ]
            )
        return "\n".join(lines)
    if eng == "matlab_mt19937":
        actual = 5489 if seed == 0 else seed
        if dist == "normal":
            return (
                f"# Equivalent in MATLAB: rng({seed}, 'twister'); z = randn({total_raw}, 1);\n"
                "import math\n"
                "from numpy.random import MT19937, RandomState\n"
                "lo, hi = 2.5, 4.2\n"
                "for _ in range(120):\n"
                "    rm = 0.5 * (lo + hi)\n"
                "    va = rm * math.exp(-0.5 * rm * rm) + math.sqrt(math.pi / 2.0) * math.erfc(rm / math.sqrt(2.0))\n"
                "    xv, ok = rm, True\n"
                "    for _i in range(254):\n"
                "        ag = va / xv + math.exp(-0.5 * xv * xv)\n"
                "        if ag >= 1.0: ok = False; break\n"
                "        xv = math.sqrt(-2.0 * math.log(ag))\n"
                "    if not ok or (va / xv + math.exp(-0.5 * xv * xv)) > 1.0: lo = rm\n"
                "    else: hi = rm\n"
                "rt = 0.5 * (lo + hi)\n"
                "va = rt * math.exp(-0.5 * rt * rt) + math.sqrt(math.pi / 2.0) * math.erfc(rt / math.sqrt(2.0))\n"
                "xt = np.zeros(257); xt[0] = va / math.exp(-0.5 * rt * rt); xt[1] = rt\n"
                "for _i in range(2, 256): xt[_i] = math.sqrt(-2.0 * math.log(va / xt[_i-1] + math.exp(-0.5 * xt[_i-1]**2)))\n"
                "zt = xt[::-1]; ft = np.exp(-0.5 * zt * zt)\n"
                f"bg = MT19937(); bg.state = {{'bit_generator': 'MT19937', 'state': {{'key': RandomState({actual}).get_state()[1], 'pos': 624}}}}\n"
                f"raw = bg.random_raw({max(2 * total_raw + 128, int(2.2 * total_raw) + 64)}).astype(np.uint64)\n"
                f"raw_draws = np.empty({total_raw}, dtype=float); _p = 0; _w = 0\n"
                "def _u53():\n"
                "    global _p\n"
                "    while True:\n"
                "        _a, _b = int(raw[_p]), int(raw[_p+1]); _p += 2\n"
                "        _u = ((_a >> 5) * 67108864.0 + (_b >> 6)) / 9007199254740992.0\n"
                "        if _u > 0.0: return _u\n"
                f"while _w < {total_raw}:\n"
                "    _a, _b = int(raw[_p]), int(raw[_p+1]); _p += 2; _k = (_b >> 24) & 0xFF\n"
                "    _us = ((((_a >> 3) << 24) | (_b & 0xFFFFFF)) - (1 << 52) + 0.5) / float(1 << 52)\n"
                "    _xv = _us * zt[_k + 1]\n"
                "    if abs(_xv) < zt[_k]: raw_draws[_w] = _xv; _w += 1\n"
                "    elif _k == 255:\n"
                "        while True:\n"
                "            _xx, _yy = -math.log(_u53()) / rt, -math.log(_u53())\n"
                "            if 2 * _yy > _xx * _xx: raw_draws[_w] = (rt + _xx) if _us >= 0 else -(rt + _xx); _w += 1; break\n"
                "    elif ft[_k+1] + _u53() * (ft[_k] - ft[_k+1]) < math.exp(-0.5 * _xv * _xv): raw_draws[_w] = _xv; _w += 1"
            )
        extra = (
            "\nfrom scipy.special import ndtri\nraw_draws = ndtri(raw_draws)"
            if dist == "norminv"
            else ""
        )
        return (
            f"# Equivalent in MATLAB: rng({seed}, 'twister'); u = rand(1, {total_raw});\n"
            f"rs = np.random.RandomState({actual})\n"
            f"raw_draws = rs.random_sample({total_raw}){extra}"
        )
    if eng == "stata_mt64":
        extra = "\nfrom scipy.special import ndtri\nraw_draws = ndtri(raw_draws)" if dist != "uniform" else ""
        return (
            f"# Equivalent in Stata 14+: set rng mt64; set seed {seed}; gen u = runiform()\n"
            f"mt = [0] * 312; mt[0] = {seed} & 0xFFFFFFFFFFFFFFFF\n"
            "for _i in range(1, 312):\n"
            "    mt[_i] = (6364136223846793005 * (mt[_i-1] ^ (mt[_i-1] >> 62)) + _i) & 0xFFFFFFFFFFFFFFFF\n"
            "mti = 312; _um = 0xFFFFFFFF80000000; _lm = 0x7FFFFFFF; _ma = 0xB5026F5AA96619E9\n"
            f"raw_draws = np.empty({total_raw}, dtype=float)\n"
            f"for _k in range({total_raw}):\n"
            "    if mti >= 312:\n"
            "        for _i in range(156):\n"
            "            _x = (mt[_i] & _um) | (mt[_i+1] & _lm); mt[_i] = mt[_i+156] ^ (_x >> 1) ^ (_ma if (_x & 1) else 0)\n"
            "        for _i in range(156, 311):\n"
            "            _x = (mt[_i] & _um) | (mt[_i+1] & _lm); mt[_i] = mt[_i-156] ^ (_x >> 1) ^ (_ma if (_x & 1) else 0)\n"
            "        _x = (mt[311] & _um) | (mt[0] & _lm); mt[311] = mt[155] ^ (_x >> 1) ^ (_ma if (_x & 1) else 0); mti = 0\n"
            "    _x = mt[mti]; mti += 1\n"
            "    _x ^= (_x >> 29) & 0x5555555555555555; _x ^= (_x << 17) & 0x71D67FFFEDA60000\n"
            "    _x ^= (_x << 37) & 0xFFF7EEE000000000; _x ^= (_x >> 43)\n"
            f"    raw_draws[_k] = ((_x >> 12) + 0.5) / 4503599627370496.0{extra}"
        )
    if eng == "stata_kiss32":
        warmup = 0 if seed == 123456789 else 100
        extra = "\nfrom scipy.special import ndtri\nraw_draws = ndtri(raw_draws)" if dist != "uniform" else ""
        return (
            f"# Equivalent in Stata <=13: set rng kiss32; set seed {seed}; gen u = runiform()\n"
            f"_x, _y, _z, _w = {seed & 0xFFFFFFFF}, 521288629, 362436069, 2262615\n"
            f"_vals = []\n"
            f"while len(_vals) < {total_raw + warmup}:\n"
            "    _x = (69069 * _x + 1234567) & 0xFFFFFFFF\n"
            "    _y ^= (_y << 13) & 0xFFFFFFFF; _y ^= (_y >> 17); _y ^= (_y << 5) & 0xFFFFFFFF\n"
            "    _z = (65184 * (_z & 0xFFFF) + (_z >> 16)) & 0xFFFFFFFF\n"
            "    _w = (63663 * (_w & 0xFFFF) + (_w >> 16)) & 0xFFFFFFFF\n"
            "    _r = (_x + _y + _z + ((_w << 16) & 0xFFFFFFFF)) & 0xFFFFFFFF\n"
            "    if _r != 0: _vals.append(_r / 4294967296.0)\n"
            f"raw_draws = np.array(_vals[{warmup}:{total_raw + warmup}], dtype=float){extra}"
        )
    if eng == "spss_mcg":
        init_s = 2000000 if seed == 0 else (seed % 2147483647 or 2000000)
        extra = "\nfrom scipy.special import ndtri\nraw_draws = ndtri(np.clip(raw_draws, 1e-15, 1.0 - 1e-15))" if dist != "uniform" else ""
        return (
            f"state = {init_s}\n"
            f"raw_draws = np.empty({total_raw}, dtype=float)\n"
            f"for _i in range({total_raw}):\n"
            "    state = (state * 397204094) % 2147483647\n"
            f"    raw_draws[_i] = state / 2147483647.0{extra}"
        )
    if eng == "excel_atp":
        s_pos = max(1, seed)
        extra = "\nfrom scipy.special import ndtri\nraw_draws = ndtri(np.clip(raw_draws, 1e-15, 1.0 - 1e-15))" if dist != "uniform" else ""
        return (
            f"_s1, _s2, _s3 = {(s_pos % 30268) + 1}, {((s_pos // 30268 + s_pos) % 30306) + 1}, {((s_pos // 917302 + s_pos * 7) % 30322) + 1}\n"
            f"raw_draws = np.empty({total_raw}, dtype=float)\n"
            f"for _i in range({total_raw}):\n"
            "    _s1 = (171 * _s1) % 30269; _s2 = (172 * _s2) % 30307; _s3 = (170 * _s3) % 30323\n"
            "    _u = (_s1 / 30269.0 + _s2 / 30307.0 + _s3 / 30323.0) % 1.0\n"
            f"    raw_draws[_i] = _u if _u > 0.0 else 1e-12{extra}"
        )
    if eng == "excel_vba":
        init_state = 0x50000 if seed == 0 else (seed & 0xFFFFFF)
        return (
            f"state = {init_state}\n"
            f"raw_draws = np.empty({total_raw}, dtype=float)\n"
            f"for _i in range({total_raw}):\n"
            "    state = (state * 1140671485 + 12820163) & 0xFFFFFF\n"
            "    raw_draws[_i] = state / 16777216.0"
        )
    if eng == "minstd_lcg":
        init_state = (seed % 2147483647) or 1
        return (
            f"state = {init_state}\n"
            f"raw_draws = np.empty({total_raw}, dtype=float)\n"
            f"for _i in range({total_raw}):\n"
            "    state = (state * 16807) % 2147483647\n"
            "    raw_draws[_i] = state / 2147483647.0"
        )
    raise ValueError(f"Unsupported engine for replay generation: {eng!r}")


def generate_replay_script(hit: VerifiedHit, language: str = "python") -> str:
    """Generate a self-contained reproduction script (zero dependency on seedtrace)."""
    total_raw = hit.raw_draw_offset + hit.obs_count * hit.raw_draw_stride
    lang = language.lower()

    if lang in ("matlab", "m") and (
        hit.engine == "matlab_mt19937"
        or (hit.engine == "numpy_mt19937" and hit.distribution == "uniform")
    ):
        seed_stmt = "rng('default');" if hit.seed in (0, 5489) else f"rng({hit.seed}, 'twister');"
        if hit.distribution == "normal":
            draw_stmt = f"raw_draws = randn({total_raw}, 1);"
        elif hit.distribution == "norminv":
            draw_stmt = f"raw_draws = norminv(rand({total_raw}, 1));"
        else:
            draw_stmt = f"raw_draws = rand({total_raw}, 1);"
        obs_str = ", ".join(f"{v:.10g}" for v in hit.observed_sample)
        sort_stmt = ["z = sort(z);"] if hit.match_mode == "order_free_sorted" else []
        if hit.match_mode == "smooth_curve_noise":
            recon_stmt = f"reconstructed = {hit.intercept:.15g} + ({hit.scale:.15g}) * diff(z, 2);"
        elif hit.trend_slope is not None:
            rec_str = ", ".join(f"{v:.10g}" for v in hit.reconstructed_sample)
            recon_stmt = f"reconstructed = [{rec_str}]';"
        else:
            recon_stmt = f"reconstructed = {hit.intercept:.15g} + ({hit.scale:.15g}) * z;"
        return "\n".join(
            [
                f"% Standalone MATLAB reproduction for {hit.locator}",
                f"% Source: {hit.source_path}",
                f"% Stream: {hit.stream_id}, seed={hit.seed}, net_bits={hit.net_bits:.2f}",
                "",
                seed_stmt,
                draw_stmt,
                f"z = raw_draws({hit.raw_draw_offset + 1}:{hit.raw_draw_stride}:{total_raw});",
                *sort_stmt,
                recon_stmt,
                f"observed_sample = [{obs_str}]';",
                "n_show = length(observed_sample);",
                "fprintf(' idx |       observed |  reconstructed |     abs_err\\n');",
                "fprintf('----------------------------------------------------\\n');",
                "for i = 1:n_show",
                "    fprintf('%4d | %14.8g | %14.8g | %11.3e\\n', i - 1, observed_sample(i), reconstructed(i), abs(observed_sample(i) - reconstructed(i)));",
                "end",
                "",
            ]
        )

    if lang == "r" and hit.engine == "r_mt19937":
        r_fn = "rnorm" if hit.distribution == "normal" else "runif"
        idx_expr = (
            f"seq({hit.raw_draw_offset + 1}, by = {hit.raw_draw_stride}, length.out = {hit.obs_count})"
        )
        obs_str = ", ".join(f"{v:.8g}" for v in hit.observed_sample)
        return "\n".join(
            [
                f"# Standalone R reproduction for {hit.locator}",
                f"# Source: {hit.source_path}",
                f"# Stream: {hit.stream_id}, seed={hit.seed}, net_bits={hit.net_bits:.2f}",
                "",
                f"set.seed({hit.seed})",
                f"raw_draws <- {r_fn}({total_raw})",
                f"z <- raw_draws[{idx_expr}]",
                *(["z <- sort(z)"] if hit.match_mode == "order_free_sorted" else []),
                f"reconstructed <- {hit.intercept:.12g} + ({hit.scale:.12g}) * z",
                f"observed_sample <- c({obs_str})",
                "n_show <- length(observed_sample)",
                "print(data.frame(",
                "  observed = observed_sample,",
                "  reconstructed = reconstructed[1:n_show],",
                "  abs_diff = abs(observed_sample - reconstructed[1:n_show])",
                "))",
                "",
            ]
        )

    gen_code = _python_generator_snippet(hit, total_raw)
    obs_repr = repr(hit.observed_sample)
    sort_line = "z = np.sort(z)\n" if hit.match_mode == "order_free_sorted" else ""

    if hit.match_mode == "smooth_curve_noise":
        recon_note = (
            "# Note: match_mode='smooth_curve_noise' compares second differences np.diff(y, 2) vs scale * np.diff(z, 2)\n"
            f"reconstructed = {hit.intercept:.15g} + ({hit.scale:.15g}) * np.diff(z, n=2)\n"
        )
        compare_target = "reconstructed[:len(observed_sample)]"
    elif hit.trend_slope is not None:
        recon_note = (
            f"# Note: match_mode='linear_trend_residual' includes companion x slope={hit.trend_slope:.12g}\n"
            f"reconstructed_sample = np.array({repr(hit.reconstructed_sample)}, dtype=float)\n"
        )
        compare_target = "reconstructed_sample"
    else:
        recon_note = f"reconstructed = {hit.intercept:.15g} + ({hit.scale:.15g}) * z\n"
        compare_target = "reconstructed[:len(observed_sample)]"

    return (
        '"""Standalone PRNG stream reproduction script (no seedtrace installation required)."""\n\n'
        "import numpy as np\n\n"
        f"# Source  : {hit.source_path}\n"
        f"# Locator : {hit.locator}\n"
        f"# Stream  : {hit.stream_id} (seed={hit.seed}, mode={hit.match_mode})\n"
        f"# Evidence: net_bits={hit.net_bits:.2f}, r={hit.pearson_r:.9f}, rel_rmse={hit.rel_rmse:.3e}\n\n"
        f"{gen_code}\n"
        f"z = raw_draws[{hit.raw_draw_offset} : {total_raw} : {hit.raw_draw_stride}]\n"
        f"{sort_line}"
        f"observed_sample = np.array({obs_repr}, dtype=float)\n"
        f"{recon_note}\n"
        f"pred = {compare_target}\n"
        'print(f"{\'idx\':>4} | {\'observed\':>14} | {\'reconstructed\':>14} | {\'abs_err\':>11}")\n'
        'print("-" * 52)\n'
        "for i, (obs_v, rec_v) in enumerate(zip(observed_sample, pred)):\n"
        '    print(f"{i:4d} | {obs_v:14.8g} | {rec_v:14.8g} | {abs(obs_v - rec_v):11.3e}")\n'
    )
