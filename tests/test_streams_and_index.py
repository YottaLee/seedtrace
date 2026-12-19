"""Unit tests for PRNG stream generators, 4-point affine-invariant fingerprints, and CSR index."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from seedtrace.index import FingerprintIndex, build_fingerprint_index, compute_window_fingerprints
from seedtrace.models import StreamSpec
from seedtrace.streams import ALL_ENGINES, build_seed_list, generate_raw_draws, generate_stream


def test_r_mt19937_bit_accuracy() -> None:
    """Verify native R MT19937 + Inversion matches R's `set.seed(42); runif(3); rnorm(1)`."""
    u = generate_raw_draws("r_mt19937", "uniform", 42, 5)
    assert np.allclose(u[:3], [0.9148060, 0.9370754, 0.2861395], atol=1e-6)

    z = generate_raw_draws("r_mt19937", "normal", 42, 4)
    assert abs(float(z[0]) - 1.3709584) < 1e-6
    assert z.shape == (4,)


def test_matlab_seed_zero_matches_5489() -> None:
    """In MATLAB rng(0, 'twister') maps seed 0 to standard MT19937 seed 5489."""
    u0 = generate_raw_draws("matlab_mt19937", "uniform", 0, 16)
    u5489 = generate_raw_draws("matlab_mt19937", "uniform", 5489, 16)
    assert np.array_equal(u0, u5489)


def test_all_engines_and_interleaved_strides() -> None:
    for eng in ALL_ENGINES:
        u = generate_raw_draws(eng, "uniform", 7, 20)
        assert u.shape == (20,)
        assert np.all(np.isfinite(u))
        assert np.all((u > 0.0) & (u < 1.0))

    full = generate_raw_draws("numpy_mt19937", "normal", 42, 40)
    even = generate_stream(StreamSpec("numpy_mt19937", "normal", "even"), 42, 20)
    odd = generate_stream(StreamSpec("numpy_mt19937", "normal", "odd"), 42, 20)
    assert np.array_equal(even, full[0::2])
    assert np.array_equal(odd, full[1::2])


def test_fingerprint_strict_affine_and_sign_invariance() -> None:
    """4-point keys must remain identical under positive and negative affine transforms."""
    x = generate_raw_draws("numpy_pcg64", "normal", 101, 80)
    offs_a, q1_a, q2_a, keys_a = compute_window_fingerprints(x)
    # Inverted scale (-7.35) + large offset (+912.4), mimicking SVG/PDF downward Y coordinates
    y = 912.4 - 7.35 * x
    offs_b, q1_b, q2_b, keys_b = compute_window_fingerprints(y)

    assert np.array_equal(offs_a, offs_b)
    assert np.array_equal(q1_a, q1_b)
    assert np.array_equal(q2_a, q2_b)
    assert np.array_equal(keys_a, keys_b)


def test_seed_catalog_and_csr_index_lookup(tmp_path: Path) -> None:
    seeds = build_seed_list(max_dense_seed=20, include_landmarks=True, extra_seeds=[777777])
    assert 0 in seeds and 20 in seeds and 1337 in seeds and 777777 in seeds

    idx_dir = build_fingerprint_index(
        index_dir=tmp_path / "idx",
        preset="quick",
        max_dense_seed=25,
        stream_length=128,
        engines=["numpy_mt19937", "r_mt19937"],
    )
    index = FingerprintIndex(idx_dir)
    assert index.num_rows > 0
    assert index.streams.shape == (index.num_rows, 128)

    query = -4.2 * generate_raw_draws("r_mt19937", "normal", 19, 60)[15:45] + 88.0
    cands = index.query_diagonal_candidates(query, radius=1)
    assert cands, "Expected diagonal candidates from CSR lookup"
    top_row, anchor_s, anchor_o, votes = cands[0]
    spec, seed = index.row_to_spec_seed(top_row)
    assert spec.engine == "r_mt19937"
    assert spec.distribution == "normal"
    assert seed == 19
    assert anchor_s - anchor_o == 15
    assert votes >= 10
