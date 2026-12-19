"""Tests for Stata/SPSS/ATP/MATLAB-Ziggurat engines, statistical binary files (.dta/.sav/.rds/.mat/.npy/.tex), and raster PNG/JPEG 2D scatter detection."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pandas as pd
import pyreadr
import pyreadstat
import pytest
from scipy.io import savemat

from seedtrace import FingerprintIndex, SeriesScanner, build_fingerprint_index, extract_from_target
from seedtrace.replay import generate_replay_script
from seedtrace.streams import generate_raw_draws


@pytest.fixture(scope="module")
def full_engine_scanner(tmp_path_factory: pytest.TempPathFactory) -> SeriesScanner:
    idx_dir = tmp_path_factory.mktemp("full_eng_idx")
    build_fingerprint_index(
        index_dir=idx_dir,
        preset="quick",
        max_dense_seed=60,
        stream_length=512,
    )
    return SeriesScanner(FingerprintIndex(idx_dir), min_net_bits=10.0)


def test_stata_spss_atp_and_matlab_ziggurat_reference_vectors() -> None:
    """Verify exact reference outputs against official Stata 14+, Stata <=13, and MATLAB documentation."""
    # Stata 14+ fresh launch runiform() first value is 0.348871704556195
    u_mt64 = generate_raw_draws("stata_mt64", "uniform", 123456789, 5)
    assert abs(float(u_mt64[0]) - 0.348871704556195) < 1e-13

    # Stata <= 13 fresh launch kiss32 runiform()
    u_kiss_launch = generate_raw_draws("stata_kiss32", "uniform", 123456789, 5)
    assert abs(float(u_kiss_launch[0]) - 0.136984078446403) < 1e-13

    # MATLAB rng('default') / rng(0, 'twister') randn(12, 1) iconic Ziggurat values (including wedge hit #8 = 3.5784)
    z_mat = generate_raw_draws("matlab_mt19937", "normal", 0, 12)
    expected_12 = [
        0.5377, 1.8339, -2.2588, 0.8622, 0.3188, -1.3077,
        -0.4336, 0.3426, 3.5784, 2.7694, -1.3499, 3.0349,
    ]
    assert np.allclose(np.round(z_mat, 4), expected_12, atol=1e-4)

    # SPSS MCG and Excel ATP bounds
    u_spss = generate_raw_draws("spss_mcg", "uniform", 2000000, 32)
    u_atp = generate_raw_draws("excel_atp", "uniform", 42, 32)
    assert np.all((u_spss > 0.0) & (u_spss < 1.0))
    assert np.all((u_atp > 0.0) & (u_atp < 1.0))


def test_statistical_binary_files_and_latex_extraction(
    tmp_path: Path,
    full_engine_scanner: SeriesScanner,
) -> None:
    """Verify .dta, .sav, .rds, .mat (v5 & v7.3 HDF5), .npy, and .tex extraction + detection + replay."""
    # 1. Stata .dta with stata_mt64 seed 2024 rounded to 1 decimal
    df_dta = pd.DataFrame(
        {
            "id": np.arange(1, 81),
            "sbp": np.round(120.0 + 15.0 * generate_raw_draws("stata_mt64", "invnormal", 2024, 80), 1),
        }
    )
    p_dta = tmp_path / "trial.dta"
    pyreadstat.write_dta(df_dta, str(p_dta))

    # 2. SPSS .sav with spss_mcg default seed 2000000
    df_sav = pd.DataFrame(
        {
            "case_id": np.arange(1, 41),
            "score": 50.0 + 10.0 * generate_raw_draws("spss_mcg", "uniform", 2000000, 40),
        }
    )
    p_sav = tmp_path / "survey.sav"
    pyreadstat.write_sav(df_sav, str(p_sav))

    # 3. R .rds with r_mt19937 seed 31
    df_rds = pd.DataFrame({"outcome": -2.0 + 4.5 * generate_raw_draws("r_mt19937", "normal", 31, 40)})
    p_rds = tmp_path / "fit.rds"
    pyreadr.write_rds(str(p_rds), df_rds)

    # 4. MATLAB v5 .mat with MATLAB Ziggurat randn seed 0 (default 5489)
    p_mat5 = tmp_path / "matlab_v5.mat"
    savemat(str(p_mat5), {"signal": 10.0 + 3.0 * generate_raw_draws("matlab_mt19937", "normal", 0, 45)})

    # 5. MATLAB v7.3 HDF5 .mat with stata_kiss32 launch seed
    p_mat73 = tmp_path / "matlab_v73.mat"
    with h5py.File(p_mat73, "w") as hf:
        hf.create_dataset(
            "kiss_vec",
            data=5.0 * generate_raw_draws("stata_kiss32", "uniform", 123456789, 50),
        )

    # 6. LaTeX .tex tabular + PGFPlots coordinates
    z_atp = generate_raw_draws("excel_atp", "invnormal", 19, 30)
    tex_rows = "\n".join(f"{i} & ${100.0 + 12.0 * v:.4f} \\pm 0.50$ \\\\" for i, v in enumerate(z_atp, 1))
    p_tex = tmp_path / "manuscript.tex"
    p_tex.write_text(
        "\\documentclass{article}\\begin{document}\n"
        "\\begin{tabular}{cc}\\toprule ID & Value \\\\ \\midrule\n"
        f"{tex_rows}\n"
        "\\bottomrule\\end{tabular}\\end{document}\n",
        encoding="utf-8",
    )

    fc, series_list = extract_from_target(tmp_path)
    assert fc == 6
    res = full_engine_scanner.scan_collection(str(tmp_path), fc, series_list)
    found_engines = {h.engine for h in res.hits}
    assert {
        "stata_mt64",
        "spss_mcg",
        "r_mt19937",
        "matlab_mt19937",
        "stata_kiss32",
        "excel_atp",
    }.issubset(found_engines), f"Found engines: {found_engines}"

    # Verify standalone replay script execution for newly added engines (MATLAB Ziggurat & Stata MT64)
    for eng_target in ("matlab_mt19937", "stata_mt64"):
        hit = next(h for h in res.hits if h.engine == eng_target)
        r_script = tmp_path / f"replay_{eng_target}.py"
        r_script.write_text(generate_replay_script(hit), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(r_script)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr


def test_raster_jpeg_overlapping_xmarkers_and_negative_control(
    tmp_path: Path,
    full_engine_scanner: SeriesScanner,
) -> None:
    """Detect seeded 2D overlapping 'x' scatter markers in a lossy JPEG with dashed grid, and 0 hits on negative JPEG."""
    os.environ["MPLCONFIGDIR"] = "/tmp/seedtrace_mpl"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Positive: two-color overlapping 'x' markers with alpha=0.5, variable sizes, dashed grid, JPEG quality=85
    rs = np.random.RandomState(42)
    fig, ax = plt.subplots(figsize=(9, 6))
    for col, (mx, sx, my, sy) in (("blue", (220, 15, 4, 1)), ("red", (280, 20, 7, 1.5))):
        gx, gy, gu = rs.normal(mx, sx, 100), rs.normal(my, sy, 100), rs.uniform(0, 1, 100)
        ax.scatter(gx, gy, marker="x", c=col, alpha=0.5, s=60 + 120 * gu)
    ax.grid(True, ls="--", alpha=0.5)
    pos_jpg = tmp_path / "pos_xmarkers.jpg"
    fig.savefig(pos_jpg, dpi=200, pil_kwargs={"quality": 85})
    plt.close(fig)

    fc_pos, s_pos = extract_from_target(pos_jpg)
    res_pos = full_engine_scanner.scan_collection(str(pos_jpg), fc_pos, s_pos)
    assert any(
        h.engine == "numpy_mt19937" and h.seed == 42 and h.match_mode == "paired_2d_cloud"
        for h in res_pos.hits
    ), f"Expected seed-42 2D cloud hit on JPEG scatter, got: {res_pos.hits}"

    # Negative: identical visual style from an unindexed seed -> must produce 0 false positives
    rng_neg = np.random.default_rng(777666555)
    fig, ax = plt.subplots(figsize=(9, 6))
    for col, (mx, sx, my, sy) in (("blue", (220, 15, 4, 1)), ("red", (280, 20, 7, 1.5))):
        ax.scatter(
            rng_neg.normal(mx, sx, 100),
            rng_neg.normal(my, sy, 100),
            marker="x",
            c=col,
            alpha=0.5,
            s=60 + 120 * rng_neg.uniform(0, 1, 100),
        )
    ax.grid(True, ls="--", alpha=0.5)
    neg_jpg = tmp_path / "neg_xmarkers.jpg"
    fig.savefig(neg_jpg, dpi=200, pil_kwargs={"quality": 85})
    plt.close(fig)

    fc_neg, s_neg = extract_from_target(neg_jpg)
    res_neg = full_engine_scanner.scan_collection(str(neg_jpg), fc_neg, s_neg)
    assert res_neg.hits == [], f"Unexpected false positive on negative JPEG: {res_neg.hits}"


def test_docx_embedded_scatter_and_stacked_excel_blocks(
    tmp_path: Path,
    full_engine_scanner: SeriesScanner,
) -> None:
    """Detect seeded scatter embedded in Word .docx media and seeded sub-table stacked in .xlsx."""
    os.environ["MPLCONFIGDIR"] = "/tmp/seedtrace_mpl"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from docx import Document
    import openpyxl

    # 1. Word .docx with an embedded PNG scatter figure (no Word text table)
    rs = np.random.RandomState(7)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(rs.normal(0, 1, 80), rs.normal(0, 1, 80), c="#1f77b4", s=35)
    png_path = tmp_path / "si_fig1.png"
    fig.savefig(png_path, dpi=180)
    plt.close(fig)

    doc = Document()
    doc.add_paragraph("Supplementary Figure S1")
    doc.add_picture(str(png_path))
    docx_path = tmp_path / "supp_info.docx"
    doc.save(str(docx_path))

    _, docx_series = extract_from_target(docx_path)
    assert any("media=" in s.locator for s in docx_series)
    res_docx = full_engine_scanner.scan_collection(str(docx_path), 1, docx_series)
    assert any(h.engine == "numpy_mt19937" and h.seed == 7 for h in res_docx.hits)

    # 2. Multi-table Excel sheet with two vertically stacked sub-tables separated by a blank row
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "SourceData"
    ws.append(["SubTableA_x", "SubTableA_y"])
    for i in range(10):
        ws.append([i, float(i * 2 + 1)])
    ws.append([None, None])  # Blank separator row
    ws.append(["SubTableB_noise"])
    seeded_col = np.random.default_rng(19).normal(5.0, 0.2, 24)
    for v in seeded_col:
        ws.append([round(float(v), 5)])
    xlsx_path = tmp_path / "stacked_source_data.xlsx"
    wb.save(xlsx_path)

    _, xlsx_series = extract_from_target(xlsx_path)
    res_xlsx = full_engine_scanner.scan_collection(str(xlsx_path), 1, xlsx_series)
    assert any(h.engine == "numpy_pcg64" and h.seed == 19 for h in res_xlsx.hits)


def test_piecewise_curve_with_quantized_pdf_tail_ripple(
    tmp_path: Path,
    full_engine_scanner: SeriesScanner,
) -> None:
    """Detect a small-amplitude seeded PRNG tail ripple after a steep decay curve in a vector PDF."""
    os.environ["MPLCONFIGDIR"] = "/tmp/seedtrace_mpl"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # First 50 steps: smooth exponential decay; last 50 steps: tiny 0.1% uniform PRNG ripple at offset 300
    t = np.arange(100, dtype=np.float64)
    y = np.empty(100, dtype=np.float64)
    y[:50] = 2.0 + 8.0 * np.exp(-t[:50] / 8.0)
    u_stream = np.random.RandomState(42).random_sample(500)
    y[50:] = y[49] + 0.004 * u_stream[300:350]

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(t, y, lw=1.2, color="#2ca02c")
    pdf_path = tmp_path / "decay_with_tail_ripple.pdf"
    fig.savefig(pdf_path)
    plt.close(fig)

    fc, pdf_series = extract_from_target(pdf_path)
    res = full_engine_scanner.scan_collection(str(pdf_path), fc, pdf_series)
    assert any(
        h.seed == 42 and h.raw_draw_offset == 300 and h.obs_start == 50 and h.obs_count == 50
        for h in res.hits
    ), f"Expected 50-point tail ripple hit at offset 300, got: {res.hits}"


def test_smooth_spectrum_second_diff_and_outlier_bridged_integers(
    tmp_path: Path,
    full_engine_scanner: SeriesScanner,
) -> None:
    """Detect PRNG noise on a multi-peak smooth spectrum, integer-clipped outliers, and mid-sheet sub-headers."""
    import openpyxl
    from seedtrace.streams.engines import generate_raw_draws

    # 1. Non-polynomial multi-peak physical Lorentzian/Gaussian spectrum + small MATLAB randn noise at offset 250
    freq = np.linspace(0.1, 10.0, 240)
    line_shape = (
        3.5 / (1.0 + ((freq - 2.4) / 0.45) ** 2)
        + 2.1 * np.exp(-0.5 * ((freq - 6.8) / 0.7) ** 2)
        + 0.15 * np.sin(0.9 * freq)
    )
    z_mat = generate_raw_draws("matlab_mt19937", "normal", 5489, 600)
    spec_pos = line_shape + 0.018 * z_mat[250:490]
    spec_neg = line_shape + 0.018 * np.random.default_rng(739182645).standard_normal(240)

    txt_pos = tmp_path / "spectrum_pos.txt"
    txt_pos.write_text(
        "\n".join(f"{x:.5f}\t{y:.6f}" for x, y in zip(freq, spec_pos)),
        encoding="utf-8",
    )
    fc_s, s_pos = extract_from_target(txt_pos)
    res_s = full_engine_scanner.scan_collection(str(txt_pos), fc_s, s_pos)
    hit_s = next(
        (
            h for h in res_s.hits
            if h.engine == "matlab_mt19937" and h.match_mode == "smooth_curve_noise" and h.raw_draw_offset == 250
        ),
        None,
    )
    assert hit_s is not None, f"Expected smooth_curve_noise hit at offset 250, got: {res_s.hits}"
    rep_py = tmp_path / "replay_smooth.py"
    rep_py.write_text(generate_replay_script(hit_s), encoding="utf-8")
    proc = subprocess.run([sys.executable, str(rep_py)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    # Negative control spectrum with identical peaks + unindexed noise -> 0 false positives
    txt_neg = tmp_path / "spectrum_neg.txt"
    txt_neg.write_text(
        "\n".join(f"{x:.5f}\t{y:.6f}" for x, y in zip(freq, spec_neg)),
        encoding="utf-8",
    )
    fc_n, s_neg = extract_from_target(txt_neg)
    res_n = full_engine_scanner.scan_collection(str(txt_neg), fc_n, s_neg)
    assert res_n.hits == [], f"Unexpected false positive on negative smooth spectrum: {res_n.hits}"

    # 2. Multi-section sheet (no blank separator row) with summary rows ('average', 'SD') + integer clipped column with outliers
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "SurveyAndSubTables"
    ws.append(["ID", "Section1_Score"])
    for i in range(1, 21):
        ws.append([i, float(i * 1.5)])
    ws.append(["average", 15.75])
    ws.append(["SD", 8.87])
    # Immediately stacked sub-table header without blank row!
    ws.append(["Respondent", "Age_Years"])
    ages = np.clip(np.round(45.0 + 12.0 * np.random.RandomState(11).standard_normal(60)), 22, 66)
    # Corrupt 6 scattered entries (+1 or +5 outlier edits)
    for bad_i in (7, 14, 23, 35, 44, 51):
        ages[bad_i] += 4.0
    for i, a in enumerate(ages, 1):
        ws.append([i, int(a)])
    ws.append(["average", float(np.mean(ages))])
    ws.append(["SD", float(np.std(ages))])
    xlsx_p = tmp_path / "multisection_clipped.xlsx"
    wb.save(xlsx_p)

    fc_x, s_x = extract_from_target(xlsx_p)
    res_x = full_engine_scanner.scan_collection(str(xlsx_p), fc_x, s_x)
    age_hit = next((h for h in res_x.hits if h.engine == "numpy_mt19937" and h.seed == 11), None)
    assert age_hit is not None, f"Expected seed=11 hit on integer clipped sub-table, got: {res_x.hits}"
    assert age_hit.obs_count >= 58, f"Expected outlier bridging to span full 60-row block, got obs_count={age_hit.obs_count}"
