"""Bit-accurate native PRNG stream generators across 11 scientific & statistical engines."""

from __future__ import annotations

from functools import lru_cache
import math
import random as _py_random
import numpy as np
from numpy.random import MT19937, PCG64, Generator, RandomState, SeedSequence
from scipy.special import ndtri

from seedtrace.models import StreamSpec

ALL_ENGINES: tuple[str, ...] = (
    "numpy_mt19937",
    "numpy_pcg64",
    "py_random",
    "r_mt19937",
    "matlab_mt19937",
    "stata_mt64",
    "stata_kiss32",
    "spss_mcg",
    "excel_vba",
    "excel_atp",
    "minstd_lcg",
)

_INV_2POW32 = 2.3283064365386963e-10  # 2^-32, exact constant in R's RNG.c & Stata kiss32
_R_INVERSION_BIG = 134217728.0        # 2^27, exact constant in R's snorm.c
_PY_RANDOM_SCALE53 = 1.0 / 9007199254740992.0  # 2^-53, exact constant in CPython _randommodule.c
_PY_RANDOM_NV_MAGIC = 4.0 * math.exp(-0.5) / math.sqrt(2.0)
_STATA_LAUNCH_SEED = 123456789
_SPSS_DEFAULT_SEED = 2000000


def _py_random_draw(seed: int, distribution: str, count: int) -> np.ndarray:
    """Bit-exact C-speed CPython `random.Random` generator via NumPy MT19937 state injection."""
    rng = _py_random.Random(int(seed))
    _, st, _ = rng.getstate()
    bg = MT19937()
    bg.state = {
        "bit_generator": "MT19937",
        "state": {
            "key": np.asarray(st[:624], dtype=np.uint32),
            "pos": int(st[624]),
        },
    }

    if distribution == "uniform":
        raw = bg.random_raw(2 * count)
        a = (raw[0::2] >> np.uint64(5)).astype(np.float64)
        b = (raw[1::2] >> np.uint64(6)).astype(np.float64)
        return (a * 67108864.0 + b) * _PY_RANDOM_SCALE53

    if distribution == "normal":
        n_pairs = (count + 1) // 2
        raw = bg.random_raw(4 * n_pairs)
        a = (raw[0::2] >> np.uint64(5)).astype(np.float64)
        b = (raw[1::2] >> np.uint64(6)).astype(np.float64)
        u = (a * 67108864.0 + b) * _PY_RANDOM_SCALE53
        x2pi = u[0::2] * (2.0 * math.pi)
        g2rad = np.sqrt(-2.0 * np.log(1.0 - u[1::2]))
        out = np.empty(2 * n_pairs, dtype=np.float64)
        out[0::2] = np.cos(x2pi) * g2rad
        out[1::2] = np.sin(x2pi) * g2rad
        return out[:count]

    if distribution == "normal_nv":
        collected: list[np.ndarray] = []
        got = 0
        while got < count:
            need_pairs = max(64, int((count - got) * 1.48) + 32)
            raw = bg.random_raw(4 * need_pairs)
            a = (raw[0::2] >> np.uint64(5)).astype(np.float64)
            b = (raw[1::2] >> np.uint64(6)).astype(np.float64)
            u = (a * 67108864.0 + b) * _PY_RANDOM_SCALE53
            u1 = u[0::2]
            u2 = 1.0 - u[1::2]
            z = _PY_RANDOM_NV_MAGIC * (u1 - 0.5) / u2
            keep = (z * z * 0.25) <= -np.log(u2)
            acc = z[keep]
            if acc.shape[0] > 0:
                collected.append(acc)
                got += int(acc.shape[0])
        return np.concatenate(collected)[:count]

    raise ValueError(f"Unsupported distribution {distribution!r} for py_random")


# ---------------------------------------------------------------------------
# R (Mersenne-Twister + Ripley 50-step LCG + 2-draw Inversion normal)
# ---------------------------------------------------------------------------

def _r_mt19937_raw_u32(seed: int, count: int) -> np.ndarray:
    """Replicate R's set.seed(seed) for RNGkind('Mersenne-Twister') at C speed via NumPy MT19937."""
    s = np.uint64(int(seed) & 0xFFFFFFFF)
    a_arr, b_arr = _affine_lcg_tables(69069, 1, 0xFFFFFFFF, 675)
    key = ((a_arr[51:] * s + b_arr[51:]) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    bg = MT19937()
    bg.state = {
        "bit_generator": "MT19937",
        "state": {"key": key, "pos": 624},
    }
    return bg.random_raw(count).astype(np.uint32, copy=False)


def _r_unif_from_raw(raw_u32: np.ndarray) -> np.ndarray:
    u = raw_u32.astype(np.float64) * _INV_2POW32
    zero_mask = u <= 0.0
    if np.any(zero_mask):
        u[zero_mask] = 0.5 * _INV_2POW32
    return u


def _r_mt19937_draw(seed: int, distribution: str, count: int) -> np.ndarray:
    if distribution == "uniform":
        return _r_unif_from_raw(_r_mt19937_raw_u32(seed, count))
    if distribution == "normal":
        raw = _r_mt19937_raw_u32(seed, 2 * count)
        u = _r_unif_from_raw(raw)
        u_combined = (np.floor(_R_INVERSION_BIG * u[0::2]) + u[1::2]) / _R_INVERSION_BIG
        return ndtri(u_combined)
    raise ValueError(f"Unsupported distribution {distribution!r} for r_mt19937")


# ---------------------------------------------------------------------------
# MATLAB ('twister' MT19937 + 53-bit rand + 256-layer Ziggurat randn)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _matlab_ziggurat_tables() -> tuple[float, np.ndarray, np.ndarray]:
    """Compute exact 256-layer Marsaglia-Tsang / MATLAB Ziggurat thresholds `zt[0..256]` and `ft`."""
    lo, hi = 2.5, 4.2
    sqrt_pi_half = math.sqrt(math.pi / 2.0)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for _ in range(120):
        r_mid = 0.5 * (lo + hi)
        v_area = r_mid * math.exp(-0.5 * r_mid * r_mid) + sqrt_pi_half * math.erfc(r_mid * inv_sqrt2)
        x = r_mid
        ok = True
        for _i in range(254):
            arg = v_area / x + math.exp(-0.5 * x * x)
            if arg >= 1.0:
                ok = False
                break
            x = math.sqrt(-2.0 * math.log(arg))
        if not ok or (v_area / x + math.exp(-0.5 * x * x)) > 1.0:
            lo = r_mid
        else:
            hi = r_mid

    r_tail = 0.5 * (lo + hi)
    v_area = r_tail * math.exp(-0.5 * r_tail * r_tail) + sqrt_pi_half * math.erfc(r_tail * inv_sqrt2)
    xt = np.zeros(257, dtype=np.float64)
    xt[0] = v_area / math.exp(-0.5 * r_tail * r_tail)
    xt[1] = r_tail
    for i in range(2, 256):
        xt[i] = math.sqrt(-2.0 * math.log(v_area / xt[i - 1] + math.exp(-0.5 * xt[i - 1] * xt[i - 1])))
    xt[256] = 0.0
    zt = np.ascontiguousarray(xt[::-1])  # zt[0]=0 .. zt[255]=R, zt[256]=V/exp(-R^2/2)
    ft = np.exp(-0.5 * zt * zt)
    return r_tail, zt, ft


def _matlab_randn_ziggurat(actual_seed: int, count: int) -> np.ndarray:
    """Bit-accurate replication of MATLAB `rng(seed, 'twister'); randn(count, 1)`."""
    r_tail, zt, ft = _matlab_ziggurat_tables()
    rs = RandomState(actual_seed)
    bg = MT19937()
    bg.state = {"bit_generator": "MT19937", "state": {"key": rs.get_state()[1], "pos": 624}}

    # Precompute vectorized rectangle candidates across pairs (cursor always advances by 2 words)
    n_pairs = max(count + 64, int(1.06 * count) + 32)
    raw = bg.random_raw(2 * n_pairs).astype(np.uint64)
    scale_u52 = 1.0 / float(1 << 52)
    bias_u52 = float(1 << 52) - 0.5

    def _decode_pairs(buf: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        aw_a = buf[0::2]
        bw_a = buf[1::2]
        idx_a = ((bw_a >> np.uint64(24)) & np.uint64(0xFF)).astype(np.intp)
        u53_a = (((aw_a >> np.uint64(3)) << np.uint64(24)) | (bw_a & np.uint64(0xFFFFFF))).astype(
            np.float64
        )
        usym_a = (u53_a - bias_u52) * scale_u52
        x_a = usym_a * zt[idx_a + 1]
        slow_a = np.flatnonzero(~(np.abs(x_a) < zt[idx_a]))
        return idx_a, usym_a, x_a, slow_a

    idx_arr, usym_arr, x_arr, slow_idx = _decode_pairs(raw)
    if slow_idx.shape[0] == 0 or int(slow_idx[0]) >= count:
        return np.ascontiguousarray(x_arr[:count])

    out = np.empty(count, dtype=np.float64)
    p_cur = 0
    s_ptr = 0
    n_slow = int(slow_idx.shape[0])

    def _grow_pairs(min_extra_pairs: int = 256) -> None:
        nonlocal raw, n_pairs, idx_arr, usym_arr, x_arr, slow_idx, n_slow, s_ptr
        more = bg.random_raw(2 * max(min_extra_pairs, 256)).astype(np.uint64)
        raw = np.concatenate([raw, more])
        n_pairs = raw.shape[0] // 2
        idx_arr, usym_arr, x_arr, slow_idx = _decode_pairs(raw)
        n_slow = int(slow_idx.shape[0])
        s_ptr = int(np.searchsorted(slow_idx, p_cur))

    def _next_u53() -> float:
        nonlocal p_cur
        while True:
            if p_cur >= n_pairs:
                _grow_pairs()
            aw = int(raw[2 * p_cur])
            bw = int(raw[2 * p_cur + 1])
            p_cur += 1
            u = ((aw >> 5) * 67108864.0 + (bw >> 6)) * (1.0 / 9007199254740992.0)
            if u > 0.0:
                return u

    written = 0
    while written < count:
        if p_cur >= n_pairs:
            _grow_pairs()
        while s_ptr < n_slow and int(slow_idx[s_ptr]) < p_cur:
            s_ptr += 1
        next_slow = int(slow_idx[s_ptr]) if s_ptr < n_slow else n_pairs
        fast_run = min(next_slow - p_cur, count - written)
        if fast_run > 0:
            out[written : written + fast_run] = x_arr[p_cur : p_cur + fast_run]
            written += fast_run
            p_cur += fast_run
            if written >= count:
                break
        if p_cur >= n_pairs:
            _grow_pairs()
            continue

        # Handle the 1.2% Ziggurat wedge or Gaussian tail draw at p_cur
        idx = int(idx_arr[p_cur])
        u_sym = float(usym_arr[p_cur])
        x_val = float(x_arr[p_cur])
        p_cur += 1
        if idx == 255:
            while True:
                xx = -math.log(_next_u53()) / r_tail
                yy = -math.log(_next_u53())
                if yy + yy > xx * xx:
                    out[written] = (r_tail + xx) if u_sym >= 0.0 else -(r_tail + xx)
                    written += 1
                    break
        else:
            if ft[idx + 1] + _next_u53() * (ft[idx] - ft[idx + 1]) < math.exp(-0.5 * x_val * x_val):
                out[written] = x_val
                written += 1
    return out


def _matlab_mt19937_draw(seed: int, distribution: str, count: int) -> np.ndarray:
    """Replicate MATLAB rng(seed, 'twister') normal (Ziggurat), uniform (53-bit), and norminv."""
    actual_seed = 5489 if int(seed) == 0 else (int(seed) & 0xFFFFFFFF)
    if distribution == "normal":
        return _matlab_randn_ziggurat(actual_seed, count)

    rs = RandomState(actual_seed)
    u = rs.random_sample(count)
    if np.any(u == 0.0):
        u = u[u > 0.0]
        while u.shape[0] < count:
            more = rs.random_sample(count - u.shape[0] + 4)
            u = np.concatenate([u, more[more > 0.0]])
        u = u[:count]
    if distribution == "uniform":
        return u
    if distribution == "norminv":
        return ndtri(u)
    raise ValueError(f"Unsupported distribution {distribution!r} for matlab_mt19937")


# ---------------------------------------------------------------------------
# Stata 14+ (64-bit Mersenne Twister mt19937-64) & Stata <= 13 (KISS32)
# ---------------------------------------------------------------------------

def _stata_mt64_uniform(seed: int, count: int) -> np.ndarray:
    """Nishimura (2000) mt19937-64 with genrand64_real3 open-interval (0, 1) scaling."""
    actual_seed = _STATA_LAUNCH_SEED if int(seed) < 0 else (int(seed) & 0xFFFFFFFFFFFFFFFF)
    mt = np.empty(312, dtype=np.uint64)
    s = actual_seed
    mt[0] = np.uint64(s)
    mult = 6364136223846793005
    mask64 = 0xFFFFFFFFFFFFFFFF
    for i in range(1, 312):
        s = (mult * (s ^ (s >> 62)) + i) & mask64
        mt[i] = np.uint64(s)

    um = np.uint64(0xFFFFFFFF80000000)
    lm = np.uint64(0x7FFFFFFF)
    mat_a = np.uint64(0xB5026F5AA96619E9)
    one = np.uint64(1)
    zero = np.uint64(0)

    n_blocks = (count + 311) // 312
    chunks: list[np.ndarray] = []

    for _ in range(n_blocks):
        x0 = (mt[:156] & um) | (mt[1:157] & lm)
        mt[:156] = mt[156:312] ^ (x0 >> one) ^ np.where((x0 & one) != zero, mat_a, zero)
        x1 = (mt[156:311] & um) | (mt[157:312] & lm)
        mt[156:311] = mt[:155] ^ (x1 >> one) ^ np.where((x1 & one) != zero, mat_a, zero)
        x_last = int((mt[311] & um) | (mt[0] & lm))
        mt[311] = np.uint64(
            int(mt[155]) ^ (x_last >> 1) ^ (0xB5026F5AA96619E9 if (x_last & 1) else 0)
        )
        chunks.append(mt.copy())

    raw = np.concatenate(chunks)[:count]
    # Vectorized 64-bit tempering across all draws simultaneously
    raw ^= (raw >> np.uint64(29)) & np.uint64(0x5555555555555555)
    raw ^= (raw << np.uint64(17)) & np.uint64(0x71D67FFFEDA60000)
    raw ^= (raw << np.uint64(37)) & np.uint64(0xFFF7EEE000000000)
    raw ^= raw >> np.uint64(43)
    _ = (um, lm, mat_a, one, zero)
    return ((raw >> np.uint64(12)).astype(np.float64) + 0.5) * (1.0 / 4503599627370496.0)


def _stata_mt64_draw(seed: int, distribution: str, count: int) -> np.ndarray:
    u = _stata_mt64_uniform(seed, count)
    if distribution == "uniform":
        return u
    if distribution in ("invnormal", "normal"):
        return ndtri(u)
    raise ValueError(f"Unsupported distribution {distribution!r} for stata_mt64")


@lru_cache(maxsize=8)
def _kiss32_seed_independent_tail(n_buf: int) -> np.ndarray:
    """Precompute `(y_k + z_k + (w_k << 16)) mod 2^32` for Stata KISS32 (independent of seed `x_0`)."""
    y = 521288629
    z = 362436069
    w = 2262615
    yzw = np.empty(n_buf, dtype=np.uint64)
    for i in range(n_buf):
        y ^= (y << 13) & 0xFFFFFFFF
        y ^= y >> 17
        y ^= (y << 5) & 0xFFFFFFFF
        z = (65184 * (z & 0xFFFF) + (z >> 16)) & 0xFFFFFFFF
        w = (63663 * (w & 0xFFFF) + (w >> 16)) & 0xFFFFFFFF
        yzw[i] = (y + z + ((w << 16) & 0xFFFFFFFF)) & 0xFFFFFFFF
    return yzw


def _stata_kiss32_uniform(seed: int, count: int) -> np.ndarray:
    """Stata <= 13 KISS32 (Marsaglia LCG + Xorshift + Stata 65184/63663 MWC), vectorized via cached tables."""
    s = int(seed) & 0xFFFFFFFF
    warmup = 0 if s == _STATA_LAUNCH_SEED else 100
    needed = count + warmup
    n_buf = needed + 8

    a_arr, b_arr = _affine_lcg_tables(69069, 1234567, 0xFFFFFFFF, n_buf)
    yzw = _kiss32_seed_independent_tail(n_buf)
    r_arr = (a_arr * np.uint64(s) + b_arr + yzw) & np.uint64(0xFFFFFFFF)
    nz = r_arr[r_arr != 0]
    if nz.shape[0] >= needed:
        return nz[warmup:needed].astype(np.float64) * _INV_2POW32

    # Ultra-rare fallback if >8 exact 32-bit zeros occurred
    x = s
    y = 521288629
    z = 362436069
    w = 2262615
    out = np.empty(count, dtype=np.float64)
    produced = 0
    seen = 0
    while produced < count:
        x = (69069 * x + 1234567) & 0xFFFFFFFF
        y ^= (y << 13) & 0xFFFFFFFF
        y ^= y >> 17
        y ^= (y << 5) & 0xFFFFFFFF
        z = (65184 * (z & 0xFFFF) + (z >> 16)) & 0xFFFFFFFF
        w = (63663 * (w & 0xFFFF) + (w >> 16)) & 0xFFFFFFFF
        r = (x + y + z + ((w << 16) & 0xFFFFFFFF)) & 0xFFFFFFFF
        if r != 0:
            if seen >= warmup:
                out[produced] = r * _INV_2POW32
                produced += 1
            seen += 1
    return out


def _stata_kiss32_draw(seed: int, distribution: str, count: int) -> np.ndarray:
    u = _stata_kiss32_uniform(seed, count)
    if distribution == "uniform":
        return u
    if distribution in ("invnormal", "normal"):
        return ndtri(u)
    raise ValueError(f"Unsupported distribution {distribution!r} for stata_kiss32")


# ---------------------------------------------------------------------------
# Vectorized power-table LCGs: SPSS MCG, Excel VBA, Excel ATP, Park-Miller
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _mod_powers(mult: int, mod: int, count: int) -> np.ndarray:
    """Precompute `[mult^1 mod m, mult^2 mod m, ..., mult^count mod m]` as uint64."""
    pows = np.empty(count, dtype=np.uint64)
    cur = 1
    for i in range(count):
        cur = (cur * mult) % mod
        pows[i] = cur
    return pows


@lru_cache(maxsize=4)
def _affine_lcg_tables(mult: int, inc: int, mask: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Precompute `(A_k, B_k)` mod (mask+1) so `x_k = (A_k * x_0 + B_k) & mask` in O(1) vector ops."""
    a_arr = np.empty(count, dtype=np.uint64)
    b_arr = np.empty(count, dtype=np.uint64)
    a_cur = 1
    b_cur = 0
    for i in range(count):
        a_cur = (a_cur * mult) & mask
        b_cur = (b_cur * mult + inc) & mask
        a_arr[i] = a_cur
        b_arr[i] = b_cur
    return a_arr, b_arr


def _spss_mcg_draw(seed: int, distribution: str, count: int) -> np.ndarray:
    """IBM SPSS `SET RNG=MC` / SAS `RANUNI` Fishman-Moore MCG: 397204094 * x mod (2^31 - 1)."""
    mod = 2147483647
    s = _SPSS_DEFAULT_SEED if int(seed) == 0 else (int(seed) % mod)
    if s <= 0:
        s = _SPSS_DEFAULT_SEED
    pows = _mod_powers(397204094, mod, count)
    states = (np.uint64(s) * pows) % np.uint64(mod)
    u = states.astype(np.float64) * (1.0 / mod)
    if distribution == "uniform":
        return u
    if distribution in ("invnormal", "normal"):
        return ndtri(np.clip(u, 1e-15, 1.0 - 1e-15))
    raise ValueError(f"Unsupported distribution {distribution!r} for spss_mcg")


def _excel_vba_draw(seed: int, distribution: str, count: int) -> np.ndarray:
    """Microsoft VBA / Excel 24-bit LCG: x_{n+1} = (1140671485*x_n + 12820163) mod 2^24."""
    if distribution != "uniform":
        raise ValueError(f"Unsupported distribution {distribution!r} for excel_vba")
    state0 = 0x50000 if int(seed) == 0 else (int(seed) & 0xFFFFFF)
    a_arr, b_arr = _affine_lcg_tables(1140671485, 12820163, 0xFFFFFF, count)
    states = (a_arr * np.uint64(state0) + b_arr) & np.uint64(0xFFFFFF)
    return states.astype(np.float64) * (1.0 / 16777216.0)


def _excel_atp_draw(seed: int, distribution: str, count: int) -> np.ndarray:
    """Wichmann-Hill AS 183 3-cycle PRNG (Excel 2003/2007 RAND & Analysis ToolPak / SPSS WH)."""
    s = max(1, int(seed))
    s1 = (s % 30268) + 1
    s2 = ((s // 30268 + s) % 30306) + 1
    s3 = ((s // 917302 + s * 7) % 30322) + 1
    p1 = _mod_powers(171, 30269, count)
    p2 = _mod_powers(172, 30307, count)
    p3 = _mod_powers(170, 30323, count)
    u1 = ((np.uint64(s1) * p1) % np.uint64(30269)).astype(np.float64) * (1.0 / 30269.0)
    u2 = ((np.uint64(s2) * p2) % np.uint64(30307)).astype(np.float64) * (1.0 / 30307.0)
    u3 = ((np.uint64(s3) * p3) % np.uint64(30323)).astype(np.float64) * (1.0 / 30323.0)
    u = np.mod(u1 + u2 + u3, 1.0)
    u = np.where(u <= 0.0, 1e-12, u)
    if distribution == "uniform":
        return u
    if distribution in ("invnormal", "normal"):
        return ndtri(np.clip(u, 1e-15, 1.0 - 1e-15))
    raise ValueError(f"Unsupported distribution {distribution!r} for excel_atp")


def _minstd_lcg_draw(seed: int, distribution: str, count: int) -> np.ndarray:
    """Park-Miller minimal standard LCG: x_{n+1} = (16807 * x_n) mod (2^31 - 1)."""
    if distribution != "uniform":
        raise ValueError(f"Unsupported distribution {distribution!r} for minstd_lcg")
    mod = 2147483647
    s = int(seed) % mod
    if s <= 0:
        s = 1
    pows = _mod_powers(16807, mod, count)
    states = (np.uint64(s) * pows) % np.uint64(mod)
    return states.astype(np.float64) * (1.0 / mod)


def generate_raw_draws(engine: str, distribution: str, seed: int, count: int) -> np.ndarray:
    """Generate `count` raw float64 values from `(engine, distribution)` at `seed`."""
    if count <= 0:
        return np.empty(0, dtype=np.float64)

    if engine == "numpy_mt19937":
        rs = RandomState(int(seed) & 0xFFFFFFFF)
        if distribution == "normal":
            return rs.standard_normal(count)
        if distribution == "uniform":
            return rs.random_sample(count)
        raise ValueError(f"Unsupported distribution {distribution!r} for {engine}")

    if engine == "numpy_pcg64":
        gen = Generator(PCG64(SeedSequence(int(seed))))
        if distribution == "normal":
            return gen.standard_normal(count)
        if distribution == "uniform":
            return gen.random(count)
        raise ValueError(f"Unsupported distribution {distribution!r} for {engine}")

    if engine == "py_random":
        return _py_random_draw(int(seed), distribution, count)

    if engine == "r_mt19937":
        return _r_mt19937_draw(int(seed), distribution, count)

    if engine == "matlab_mt19937":
        return _matlab_mt19937_draw(int(seed), distribution, count)

    if engine == "stata_mt64":
        return _stata_mt64_draw(int(seed), distribution, count)

    if engine == "stata_kiss32":
        return _stata_kiss32_draw(int(seed), distribution, count)

    if engine == "spss_mcg":
        return _spss_mcg_draw(int(seed), distribution, count)

    if engine == "excel_vba":
        return _excel_vba_draw(int(seed), distribution, count)

    if engine == "excel_atp":
        return _excel_atp_draw(int(seed), distribution, count)

    if engine == "minstd_lcg":
        return _minstd_lcg_draw(int(seed), distribution, count)

    raise ValueError(f"Unknown PRNG engine: {engine!r}")


def generate_stream(spec: StreamSpec, seed: int, length: int) -> np.ndarray:
    """Generate `length` values according to `spec` (handling contiguous, even, or odd stride)."""
    if spec.stride_mode == "contiguous":
        return generate_raw_draws(spec.engine, spec.distribution, seed, length)
    if spec.stride_mode == "even":
        raw = generate_raw_draws(spec.engine, spec.distribution, seed, 2 * length)
        return np.ascontiguousarray(raw[0::2])
    if spec.stride_mode == "odd":
        raw = generate_raw_draws(spec.engine, spec.distribution, seed, 2 * length)
        return np.ascontiguousarray(raw[1::2])
    raise ValueError(f"Unknown stride_mode: {spec.stride_mode!r}")
