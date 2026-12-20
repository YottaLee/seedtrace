"""End-to-end tests for multi-format extractors, archives, CLI subcommands, and standalone replay execution."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from docx import Document
import numpy as np

from seedtrace.cli import main as cli_main
from seedtrace.extractors import extract_from_target
from seedtrace.streams import generate_raw_draws


def test_multiformat_extractors_and_zip_archive(tmp_path: Path) -> None:
    """Verify extraction across CSV (± uncertainty & Unicode minus), HTML, Markdown, DOCX, and ZIP."""
    z1 = generate_raw_draws("numpy_mt19937", "normal", 11, 16)
    z2 = generate_raw_draws("numpy_pcg64", "uniform", 12, 16)

    # 1. CSV with Unicode minus (−) and mean ± uncertainty compound cells
    csv_lines = ["group,metric"]
    for a, b in zip(z1, z2):
        s_a = f"{a:.4f}".replace("-", "\u2212")
        csv_lines.append(f"g,{s_a} ± {b:.4f}")
    csv_p = tmp_path / "compound.csv"
    csv_p.write_text("\n".join(csv_lines), encoding="utf-8")

    # 2. Markdown pipe table
    md_lines = ["| idx | val |", "| --- | --- |"]
    for i, a in enumerate(z1):
        md_lines.append(f"| {i} | {10.0 + a:.5f} |")
    md_p = tmp_path / "notes.md"
    md_p.write_text("\n".join(md_lines), encoding="utf-8")

    # 3. HTML table
    tr_rows = "".join(f"<tr><td>{i}</td><td>{b:.5f}</td></tr>" for i, b in enumerate(z2))
    html_p = tmp_path / "table.html"
    html_p.write_text(f"<html><body><table><tr><th>i</th><th>u</th></tr>{tr_rows}</table></body></html>", encoding="utf-8")

    # 4. Word .docx table
    doc = Document()
    tbl = doc.add_table(rows=1, cols=2)
    tbl.rows[0].cells[0].text = "idx"
    tbl.rows[0].cells[1].text = "measurement"
    for i, a in enumerate(z1):
        row_cells = tbl.add_row().cells
        row_cells[0].text = str(i)
        row_cells[1].text = f"{2.5 * a:.5f}"
    docx_p = tmp_path / "report.docx"
    doc.save(str(docx_p))

    # Pack into a .zip archive and verify archive dispatcher
    zip_p = tmp_path / "bundle.zip"
    with zipfile.ZipFile(zip_p, "w") as zf:
        for fp in (csv_p, md_p, html_p, docx_p):
            zf.write(fp, arcname=fp.name)

    files_cnt, extracted = extract_from_target(zip_p)
    assert files_cnt == 4
    formats = {s.format_type for s in extracted}
    assert {"csv", "markdown", "html", "docx"}.issubset(formats)
    # Compound CSV column must emit both primary and ±uncertainty series
    csv_locators = [s.locator for s in extracted if s.format_type == "csv"]
    assert any("±uncertainty" in loc for loc in csv_locators)


def test_cli_end_to_end_demo_scan_report_and_replay(tmp_path: Path) -> None:
    """Exercise the full CLI workflow (`index`, `demo`, `scan`, `report`, `replay`) and run replay script."""
    os.environ["MPLCONFIGDIR"] = "/tmp/seedtrace_mpl"
    idx_dir = tmp_path / "index"
    demo_dir = tmp_path / "demo_files"
    json_out = tmp_path / "runs" / "scan.json"
    csv_out = tmp_path / "runs" / "scan.csv"
    replay_py = tmp_path / "runs" / "replay0.py"

    # 1. Build compact index covering demo seeds (42, 99, 123, 7, 1337)
    rc = cli_main(
        [
            "index",
            "--index-dir",
            str(idx_dir),
            "--preset",
            "quick",
            "--max-seed",
            "130",
            "--stream-len",
            "256",
        ]
    )
    assert rc == 0
    assert cli_main(["index", "--index-dir", str(idx_dir), "--info"]) == 0

    # 2. Generate demo files (CSV, XLSX, SVG, PDF)
    assert cli_main(["demo", str(demo_dir)]) == 0

    # 3. Scan demo directory
    rc_scan = cli_main(
        [
            "scan",
            str(demo_dir),
            "--index-dir",
            str(idx_dir),
            "--out-json",
            str(json_out),
            "--out-csv",
            str(csv_out),
        ]
    )
    assert rc_scan == 0
    assert json_out.is_file() and csv_out.is_file()

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    hits = payload["hits"]
    hit_formats = {h["format_type"] for h in hits}
    hit_seeds = {h["seed"] for h in hits}

    # Verify hits across CSV, XLSX, SVG, AND PDF vector plot, while Unseeded_Control has 0 hits!
    assert {"csv", "xlsx", "svg", "pdf_vector"}.issubset(hit_formats), f"Got formats: {hit_formats}"
    assert {7, 42, 99, 123, 1337}.issubset(hit_seeds), f"Got seeds: {hit_seeds}"
    assert not any("Unseeded_Control" in h["locator"] for h in hits)

    # Check 2D sibling pairing on the SVG scatter plot (seed 42 even/odd)
    svg_hits = [h for h in hits if h["format_type"] == "svg"]
    assert len(svg_hits) >= 2
    assert any(h["paired_2d_partner"] for h in svg_hits)

    # 4. Filter report via `seedtrace report`
    assert cli_main(["report", str(json_out), "--tier", "high"]) == 0

    # 5. Generate standalone Python reproduction script and execute it in an isolated directory!
    assert cli_main(["replay", str(json_out), "--hit", "0", "--out", str(replay_py)]) == 0
    assert replay_py.is_file()

    proc = subprocess.run(
        [sys.executable, str(replay_py)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "reconstructed" in proc.stdout


def test_cli_zero_setup_multi_target_outdir_and_matlab_replay(tmp_path: Path) -> None:
    """Verify first-run auto-build, multi-file scan, --out-dir bundle, arg-free replay/report, and MATLAB export."""
    fresh_idx = tmp_path / "fresh_auto_idx"
    bundle_dir = tmp_path / "audit_bundle"

    # File A: MATLAB default randn column; File B: R rnorm column
    z_mat = generate_raw_draws("matlab_mt19937", "normal", 5489, 24)
    csv_a = tmp_path / "matlab_data.csv"
    csv_a.write_text("val\n" + "\n".join(f"{10.0 + 2.0 * v:.6f}" for v in z_mat), encoding="utf-8")

    z_r = generate_raw_draws("r_mt19937", "normal", 42, 24)
    csv_b = tmp_path / "r_data.csv"
    csv_b.write_text("val\n" + "\n".join(f"{5.0 + 0.5 * v:.6f}" for v in z_r), encoding="utf-8")

    # 1. One-line scan with NO pre-existing index, 2 separate target files, and --out-dir bundle
    rc = cli_main(
        [
            "scan",
            str(csv_a),
            str(csv_b),
            "--index-dir",
            str(fresh_idx),
            "--preset",
            "quick",
            "--out-dir",
            str(bundle_dir),
            "--quiet",
        ]
    )
    assert rc == 0
    assert (fresh_idx / "manifest.json").is_file()
    assert (fresh_idx / "last_scan.json").is_file()
    assert (bundle_dir / "report.md").is_file()
    assert (bundle_dir / "report.json").is_file()
    assert (bundle_dir / "hits.csv").is_file()
    assert any((bundle_dir / "replays").glob("*.m"))
    assert any((bundle_dir / "replays").glob("*.R"))

    # 2. Argument-free `seedtrace report` and `seedtrace replay` using cached last_scan.json + `--lang matlab`
    assert cli_main(["report", "--index-dir", str(fresh_idx), "--tier", "high"]) == 0
    mat_out = tmp_path / "repro.m"
    payload = json.loads((bundle_dir / "report.json").read_text(encoding="utf-8"))
    mat_hit_idx = next(i for i, h in enumerate(payload["hits"]) if h["engine"] == "matlab_mt19937")
    assert (
        cli_main(
            [
                "replay",
                "--index-dir",
                str(fresh_idx),
                "--hit",
                str(mat_hit_idx),
                "--lang",
                "matlab",
                "--out",
                str(mat_out),
            ]
        )
        == 0
    )
    mat_txt = mat_out.read_text(encoding="utf-8")
    assert "rng('default');" in mat_txt and "randn(" in mat_txt

    # 3. Multi-core `--workers 2` batch scan must match single-worker hits and FWER net_bits identically
    par_json = tmp_path / "par_scan.json"
    assert (
        cli_main(
            [
                "scan",
                str(csv_a),
                str(csv_b),
                "--index-dir",
                str(fresh_idx),
                "--workers",
                "2",
                "--out-json",
                str(par_json),
                "--quiet",
            ]
        )
        == 0
    )
    par_payload = json.loads(par_json.read_text(encoding="utf-8"))
    assert len(par_payload["hits"]) == len(payload["hits"])
    for h_seq, h_par in zip(payload["hits"], par_payload["hits"]):
        assert h_seq["stream_id"] == h_par["stream_id"]
        assert h_seq["seed"] == h_par["seed"]
        assert abs(h_seq["net_bits"] - h_par["net_bits"]) < 1e-9
