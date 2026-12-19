"""Unit tests for all 4 matching passes, block growth outlier trimming, and null false-positive control."""

from __future__ import annotations

from pathlib import Path
import pytest
import numpy as np

from seedtrace.index import FingerprintIndex, build_fingerprint_index
from seedtrace.match import SeriesScanner
from seedtrace.models import ExtractedSeries
from seedtrace.streams import generate_raw_draws


@pytest.fixture(scope="module")
def shared_scanner(tmp_path_factory: pytest.TempPathFactory) -> SeriesScanner:
    idx_dir = tmp_path_factory.mktemp("shared_idx")
    build_fingerprint_index(
        index_dir=idx_dir,
        preset="quick",
        max_dense_seed=60,
        stream_length=256,
    )
    return SeriesScanner(FingerprintIndex(idx_dir), min_net_bits=10.0)


def test_exact_ordered_with_outlier_legend_markers(shared_scanner: SeriesScanner) -> None:
    """Block growth from the 4-point anchor must ignore unrelated leading/trailing outlier points."""
    core = 25.0 + 6.0 * generate_raw_draws("numpy_mt19937", "normal", 42, 50)[8:40]
    # Prepend 1 legend marker at +500 and append 1 outlier at -300
    contaminated = np.concatenate([[500.0], core, [-300.0]])
    series = ExtractedSeries(
        series_id="s_outlier",
        source_path="fig.pdf",
        format_type="pdf_vector",
        kind="scatter_y",
        locator="page=1 cluster=0 axis=y",
        values=contaminated,
    )
    hits = shared_scanner.scan_series(series)
    assert hits, "Expected hit despite leading/trailing legend outlier dots"
    top = hits[0]
    assert top.engine == "numpy_mt19937"
    assert top.seed == 42
    assert top.obs_start == 1
    assert top.obs_count == 32
    assert top.stream_offset == 8
    assert top.net_bits > 100.0


def test_heavily_rounded_correlation_pass(shared_scanner: SeriesScanner) -> None:
    """1-decimal rounded sequence should still be caught via correlation pass with bounded bits."""
    raw = generate_raw_draws("py_random", "normal", 33, 35)
    rounded_1dec = np.round(10.0 + 5.0 * raw, 1)
    series = ExtractedSeries(
        series_id="s_round1",
        source_path="table.csv",
        format_type="csv",
        kind="table_column",
        locator="table0 col=1",
        values=rounded_1dec,
        decimal_places=1,
    )
    hits = shared_scanner.scan_series(series)
    assert hits, "Expected 1-decimal rounded sequence to be detected"
    assert hits[0].engine == "py_random"
    assert hits[0].seed == 33
    assert hits[0].net_bits >= 15.0


def test_linear_trend_residual_pass(shared_scanner: SeriesScanner) -> None:
    """Detect seeded noise added onto a strong linear trend y = alpha + beta*x + sigma*z."""
    x = np.linspace(0.0, 20.0, 40)
    noise = generate_raw_draws("r_mt19937", "normal", 17, 40)
    y = -3.5 + 4.2 * x + 0.6 * noise
    series = ExtractedSeries(
        series_id="s_trend",
        source_path="reg.csv",
        format_type="csv",
        kind="table_column",
        locator="table0 col=1 (y)",
        values=y,
        paired_values=x,
        paired_locator="table0 col=0 (x)",
    )
    hits = shared_scanner.scan_series(series)
    assert hits
    top = hits[0]
    assert top.match_mode == "linear_trend_residual"
    assert top.engine == "r_mt19937"
    assert top.seed == 17
    assert top.trend_slope is not None and abs(top.trend_slope - 4.2) < 0.15


def test_order_free_sorted_with_negative_scale(shared_scanner: SeriesScanner) -> None:
    """Detect sorted values even when scaled by a negative factor before sorting."""
    z = generate_raw_draws("numpy_pcg64", "normal", 21, 36)
    y_sorted = np.sort(50.0 - 9.0 * z)
    series = ExtractedSeries(
        series_id="s_sorted_neg",
        source_path="sorted.csv",
        format_type="csv",
        kind="table_column",
        locator="table0 col=0",
        values=y_sorted,
    )
    hits = shared_scanner.scan_series(series)
    assert hits
    assert hits[0].match_mode == "order_free_sorted"
    assert hits[0].engine == "numpy_pcg64"
    assert hits[0].seed == 21
    assert hits[0].net_bits > 20.0


def test_false_positive_null_control(shared_scanner: SeriesScanner) -> None:
    """Unseeded sequences, sorted independent normals, grids, and binary columns must give 0 hits."""
    unindexed_rng = np.random.default_rng(987654321987654321)
    null_series: list[ExtractedSeries] = []

    # 30 independent unseeded Gaussian & Uniform sequences
    for i in range(30):
        vals = unindexed_rng.standard_normal(35) if i % 2 == 0 else unindexed_rng.random(35)
        null_series.append(
            ExtractedSeries(f"null_{i}", "null.csv", "csv", "table_column", f"c{i}", vals)
        )

    # 15 independent SORTED Gaussian sequences (crucial test of the -log2(n!) Weyl-chamber penalty!)
    for i in range(15):
        svals = np.sort(unindexed_rng.standard_normal(35))
        null_series.append(
            ExtractedSeries(f"snull_{i}", "null.csv", "csv", "table_column", f"sc{i}", svals)
        )

    # Degenerate grids, integer IDs, and low-cardinality discrete sequences
    null_series.append(
        ExtractedSeries("grid", "null.csv", "csv", "table_column", "id", np.arange(1, 51, dtype=float))
    )
    null_series.append(
        ExtractedSeries("bin", "null.csv", "csv", "table_column", "flag", np.tile([0.0, 1.0], 25))
    )

    report = shared_scanner.scan_collection("null_suite", 1, null_series)
    assert report.hits == [], f"Unexpected false positive(s): {report.hits}"
