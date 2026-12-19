"""Synthetic sample generator for testing and demonstrating seedtrace end-to-end."""

from __future__ import annotations

import csv
from pathlib import Path
import secrets

import numpy as np
import openpyxl

from seedtrace.streams.engines import generate_raw_draws


def _write_demo_svg(path: Path, xs: np.ndarray, ys: np.ndarray) -> None:
    """Write a clean standalone SVG scatter plot with an inverted screen Y-axis."""
    width, height, pad = 640.0, 480.0, 50.0
    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    y_min, y_max = float(np.min(ys)), float(np.max(ys))
    sx = (width - 2 * pad) / max(x_max - x_min, 1e-9)
    sy = (height - 2 * pad) / max(y_max - y_min, 1e-9)

    circles: list[str] = []
    for x, y in zip(xs, ys):
        px = pad + (float(x) - x_min) * sx
        # Standard SVG screen coordinates: y points downward (negative affine scale!)
        py = height - pad - (float(y) - y_min) * sy
        circles.append(
            f'    <circle cx="{px:.4f}" cy="{py:.4f}" r="3.5" fill="#2563eb" opacity="0.85" />'
        )

    svg_text = "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(width)}" height="{int(height)}" viewBox="0 0 {int(width)} {int(height)}">',
            '  <rect width="100%" height="100%" fill="#ffffff" />',
            f'  <line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#334155" stroke-width="1.5" />',
            f'  <line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="#334155" stroke-width="1.5" />',
            '  <g id="scatter_series_0">',
            *circles,
            "  </g>",
            "</svg>",
            "",
        ]
    )
    path.write_text(svg_text, encoding="utf-8")


def _write_demo_pdf(path: Path, xs: np.ndarray, ys: np.ndarray) -> None:
    """Write a vector scatter PDF using Matplotlib if available, else minimal raw PDF vector stream."""
    try:
        import os
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/seedtrace_mpl")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4.2))
        ax.scatter(xs, ys, s=26, color="#0f766e", label="Observed cohort")
        ax.set_xlabel("Baseline index")
        ax.set_ylabel("Response metric")
        ax.set_title("Vector Scatter Demo")
        fig.tight_layout()
        fig.savefig(path, format="pdf")
        plt.close(fig)
        return
    except Exception:
        pass

    # Pure-Python minimal valid PDF fallback with inline rectangular markers
    width, height, pad = 500.0, 360.0, 40.0
    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    y_min, y_max = float(np.min(ys)), float(np.max(ys))
    sx = (width - 2 * pad) / max(x_max - x_min, 1e-9)
    sy = (height - 2 * pad) / max(y_max - y_min, 1e-9)

    ops = ["0.06 0.46 0.43 rg"]
    for x, y in zip(xs, ys):
        px = pad + (float(x) - x_min) * sx
        py = pad + (float(y) - y_min) * sy
        ops.append(f"{px - 2.0:.4f} {py - 2.0:.4f} 4.0 4.0 re f")
    stream_bytes = ("\n".join(ops)).encode("ascii")

    objs: list[bytes] = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 500 360] /Contents 4 0 R >> endobj\n",
        f"4 0 obj << /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
        + stream_bytes
        + b"\nendstream\nendobj\n",
    ]
    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray(header)
    for obj in objs:
        offsets.append(len(body))
        body.extend(obj)
    xref_pos = len(body)
    xref = [f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n"]
    for off in offsets:
        xref.append(f"{off:010d} 00000 n \n")
    trailer = (
        "".join(xref)
        + f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    )
    body.extend(trailer.encode("ascii"))
    path.write_bytes(bytes(body))


def generate_demo_suite(out_dir: str | Path) -> list[Path]:
    """Create a folder of seeded test artifacts and unseeded negative controls."""
    dest = Path(out_dir).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    n = 36
    # 1. CSV with rounded NumPy seed-42 normal, linear trend + R seed-123 normal, and sorted PCG64 seed-7
    csv_path = dest / "seeded_measurements.csv"
    col_idx = np.arange(1, n + 1)
    x_dose = np.linspace(0.5, 9.25, n)
    np42 = np.round(12.5 + 3.2 * generate_raw_draws("numpy_mt19937", "normal", 42, n), 2)
    r123_trend = 4.0 + 1.85 * x_dose + 0.45 * generate_raw_draws("r_mt19937", "normal", 123, n)
    pcg7_sorted = np.sort(100.0 + 25.0 * generate_raw_draws("numpy_pcg64", "uniform", 7, n))

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sample_id", "dose_mg", "biomarker_rounded", "linear_response", "sorted_quantile"])
        for i in range(n):
            writer.writerow(
                [
                    int(col_idx[i]),
                    f"{x_dose[i]:.4f}",
                    f"{np42[i]:.2f}",
                    f"{r123_trend[i]:.6f}",
                    f"{pcg7_sorted[i]:.6f}",
                ]
            )
    created.append(csv_path)

    # 2. Excel workbook with Python stdlib random seed-99 sheet + true OS-entropy negative control sheet
    xlsx_path = dest / "workbook_audit.xlsx"
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Seeded_Run"
    ws1.append(["trial", "reading"])
    py99 = 50.0 + 8.0 * generate_raw_draws("py_random", "normal", 99, 30)
    for i, val in enumerate(py99, start=1):
        ws1.append([i, float(val)])

    ws2 = wb.create_sheet("Unseeded_Control")
    ws2.append(["trial", "genuine_entropy"])
    unseeded_rng = np.random.default_rng(secrets.randbits(128))
    for i, val in enumerate(unseeded_rng.standard_normal(40), start=1):
        ws2.append([i, float(20.0 + 4.0 * val)])
    wb.save(xlsx_path)
    created.append(xlsx_path)

    # 3. SVG 2D scatter plot from interleaved 2-column NumPy RandomState(42).randn(60, 2)
    svg_path = dest / "scatter_2d_seed42.svg"
    xy42 = np.random.RandomState(42).randn(60, 2)
    _write_demo_svg(svg_path, 10.0 + 2.0 * xy42[:, 0], -5.0 + 4.0 * xy42[:, 1])
    created.append(svg_path)

    # 4. PDF vector scatter plot from NumPy PCG64 seed-1337
    pdf_path = dest / "vector_figure_seed1337.pdf"
    rng1337 = np.random.default_rng(1337)
    px = 2.0 + 0.8 * rng1337.standard_normal(50)
    py = 15.0 - 3.5 * rng1337.standard_normal(50)
    _write_demo_pdf(pdf_path, px, py)
    created.append(pdf_path)

    return created
