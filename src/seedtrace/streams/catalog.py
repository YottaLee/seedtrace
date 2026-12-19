"""Curated seed catalogs and stream preset definitions."""

from __future__ import annotations

from seedtrace.models import StreamSpec

STATA_LAUNCH_SEED = 123456789
SPSS_DEFAULT_SEED = 2000000
MATLAB_DEFAULT_SEED = 5489
VBA_DEFAULT_STATE = 327680  # 0x50000

# High-frequency human-chosen, textbook, competition, and default library seeds.
LANDMARK_SEEDS: tuple[int, ...] = (
    # Powers of two and nearby masks
    1024, 2048, 4096, 8192, 16384, 32768, 65535, 65536, 131072, 262144, 524288, 1048576,
    # Repeating digits and round numbers
    1000, 1111, 2000, 2222, 3000, 3333, 4000, 4444, 5000, 5555,
    6000, 6666, 7000, 7777, 8000, 8888, 9000, 9999, 10000,
    11111, 22222, 33333, 44444, 55555, 66666, 77777, 88888, 99999,
    100000, 111111, 999999, 1000000,
    # Keyboard / sequential patterns
    1234, 2345, 3456, 4321, 4567, 5432, 5678, 6789, 8765, 9876,
    12345, 54321, 123456, 654321, 1234567, 7654321, 12345678, 123456789, 987654321,
    101010, 121212, 4242, 424242, 42000, 1337, 31337, 7331, 8080, 8000, 3000,
    # Mathematical constants (pi, e, phi, sqrt2)
    3141, 31415, 314159, 3141592, 31415926,
    2718, 27182, 271828, 2718281,
    1618, 16180, 161803, 1414, 14142, 141421,
    # Calendar years and common ML / YYYYMMDD seeds (standard preset already covers 0..1999 densely)
    *range(1990, 2036),
    3407, 114514, 19260817,
    20200101, 20210101, 20220101, 20230101, 20240101, 20250101, 20260101,
    # Software default startup / launch seeds
    MATLAB_DEFAULT_SEED,   # 5489: MT19937 reference & MATLAB rng('default')
    VBA_DEFAULT_STATE,     # 327680: Excel/VBA Rnd initial 24-bit state (0x50000)
    STATA_LAUNCH_SEED,     # 123456789: Stata fresh session startup seed
    SPSS_DEFAULT_SEED,     # 2000000: IBM SPSS default startup seed
    20180501,
)


def build_seed_list(
    max_dense_seed: int = 999,
    include_landmarks: bool = True,
    extra_seeds: list[int] | None = None,
) -> list[int]:
    """Return a sorted, deduplicated list of non-negative integer seeds."""
    seeds: set[int] = set(range(0, max(0, max_dense_seed) + 1))
    if include_landmarks:
        seeds.update(s for s in LANDMARK_SEEDS if s >= 0)
    if extra_seeds:
        seeds.update(s for s in extra_seeds if s >= 0)
    return sorted(seeds)


def default_stream_specs(
    engines: list[str] | None = None,
    include_interleaved: bool = True,
) -> list[StreamSpec]:
    """Return the standard catalog of PRNG stream specifications to index."""
    base_pairs: list[tuple[str, str, bool]] = [
        # (engine, distribution, supports_2d_interleave)
        ("numpy_mt19937", "normal", True),
        ("numpy_mt19937", "uniform", True),
        ("numpy_pcg64", "normal", True),
        ("numpy_pcg64", "uniform", True),
        ("py_random", "uniform", True),
        ("py_random", "normal", True),
        ("r_mt19937", "normal", True),
        ("r_mt19937", "uniform", True),
        ("matlab_mt19937", "normal", True),
        ("matlab_mt19937", "uniform", False),
        ("matlab_mt19937", "norminv", False),
        ("stata_mt64", "uniform", False),
        ("stata_mt64", "invnormal", False),
        ("stata_kiss32", "uniform", False),
        ("stata_kiss32", "invnormal", False),
        ("spss_mcg", "uniform", False),
        ("spss_mcg", "invnormal", False),
        ("excel_vba", "uniform", False),
        ("excel_atp", "uniform", False),
        ("excel_atp", "invnormal", False),
        ("minstd_lcg", "uniform", False),
    ]
    allowed = set(engines) if engines else None
    specs: list[StreamSpec] = []
    for eng, dist, interleave in base_pairs:
        if allowed is not None and eng not in allowed:
            continue
        specs.append(StreamSpec(engine=eng, distribution=dist, stride_mode="contiguous"))
        if include_interleaved and interleave:
            specs.append(StreamSpec(engine=eng, distribution=dist, stride_mode="even"))
            specs.append(StreamSpec(engine=eng, distribution=dist, stride_mode="odd"))
    return specs
