"""Pure-Python PDF vector graphic (Form XObject stamps, inline markers, curves) and table extractor."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pdfplumber
from pypdf import PdfReader
from pypdf.generic import ContentStream

from seedtrace.extractors.raster_scatter import extract_raster_from_bytes
from seedtrace.extractors.tabular import rows_to_series
from seedtrace.models import ExtractedSeries

PdfMatrix = tuple[float, float, float, float, float, float]  # Row-vector PDF matrix [a b c d e f]
PDF_IDENTITY: PdfMatrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _pdf_premultiply(m_new: PdfMatrix, ctm: PdfMatrix) -> PdfMatrix:
    """ISO 32000-1 row-vector concatenation: CTM' = M_new * CTM."""
    a, b, c, d, e, f = m_new
    A, B, C, D, E, F = ctm
    return (
        a * A + b * C,
        a * B + b * D,
        c * A + d * C,
        c * B + d * D,
        e * A + f * C + E,
        e * B + f * D + F,
    )


def _pdf_transform_pt(ctm: PdfMatrix, x: float, y: float) -> tuple[float, float]:
    A, B, C, D, E, F = ctm
    return A * x + C * y + E, B * x + D * y + F


def _num(val: Any) -> float:
    return float(val)


def _extract_page_vector_primitives(
    page: Any,
    reader: PdfReader,
    page_idx: int,
    min_len: int = 6,
) -> list[ExtractedSeries]:
    """Walk a PDF page's ContentStream with full CTM stack and Form XObject handling."""
    contents = page.get_contents()
    if contents is None:
        return []

    marker_clusters: dict[str, list[tuple[float, float]]] = defaultdict(list)
    curves: list[tuple[str, list[tuple[float, float]]]] = []

    def _walk_stream(
        stream_obj: Any,
        resources: Any,
        init_ctm: PdfMatrix,
        init_fill: str,
        init_stroke: str,
        depth: int = 0,
    ) -> None:
        if depth > 8 or stream_obj is None:
            return
        try:
            cs = ContentStream(stream_obj, reader)
        except Exception:
            return

        res_dict = resources.get_object() if hasattr(resources, "get_object") else (resources or {})
        xobjects = res_dict.get("/XObject", {})
        if hasattr(xobjects, "get_object"):
            xobjects = xobjects.get_object()

        ctm: PdfMatrix = init_ctm
        fill_col: str = init_fill
        stroke_col: str = init_stroke
        state_stack: list[tuple[PdfMatrix, str, str]] = []

        cur_pts: list[tuple[float, float]] = []
        closed_subpath = False
        in_text = False

        for operands, op_bytes in cs.operations:
            op = op_bytes.decode("latin1", errors="ignore") if isinstance(op_bytes, bytes) else str(op_bytes)

            if op == "BT":
                in_text = True
                continue
            if op == "ET":
                in_text = False
                continue
            if in_text:
                continue

            if op == "q":
                state_stack.append((ctm, fill_col, stroke_col))
            elif op == "Q":
                if state_stack:
                    ctm, fill_col, stroke_col = state_stack.pop()
            elif op == "cm" and len(operands) == 6:
                m_new = (
                    _num(operands[0]),
                    _num(operands[1]),
                    _num(operands[2]),
                    _num(operands[3]),
                    _num(operands[4]),
                    _num(operands[5]),
                )
                ctm = _pdf_premultiply(m_new, ctm)

            # Fill and stroke color tracking (separates multi-series scatter plots sharing a marker shape)
            elif op in ("rg", "g", "k", "sc", "scn"):
                nums = [round(_num(o), 3) for o in operands if isinstance(o, (int, float)) or hasattr(o, "__float__")]
                if nums:
                    fill_col = ",".join(str(v) for v in nums)
            elif op in ("RG", "G", "K", "SC", "SCN"):
                nums = [round(_num(o), 3) for o in operands if isinstance(o, (int, float)) or hasattr(o, "__float__")]
                if nums:
                    stroke_col = ",".join(str(v) for v in nums)

            # Path construction operators
            elif op == "m" and len(operands) == 2:
                cur_pts.append(_pdf_transform_pt(ctm, _num(operands[0]), _num(operands[1])))
            elif op == "l" and len(operands) == 2:
                cur_pts.append(_pdf_transform_pt(ctm, _num(operands[0]), _num(operands[1])))
            elif op == "c" and len(operands) == 6:
                cur_pts.append(_pdf_transform_pt(ctm, _num(operands[4]), _num(operands[5])))
            elif op in ("v", "y") and len(operands) == 4:
                cur_pts.append(_pdf_transform_pt(ctm, _num(operands[2]), _num(operands[3])))
            elif op == "re" and len(operands) == 4:
                rx, ry, rw, rh = (_num(operands[0]), _num(operands[1]), _num(operands[2]), _num(operands[3]))
                cur_pts.extend(
                    [
                        _pdf_transform_pt(ctm, rx, ry),
                        _pdf_transform_pt(ctm, rx + rw, ry),
                        _pdf_transform_pt(ctm, rx + rw, ry + rh),
                        _pdf_transform_pt(ctm, rx, ry + rh),
                    ]
                )
                closed_subpath = True
            elif op == "h":
                closed_subpath = True

            # Path-end no-op (clipping path clear)
            elif op == "n":
                cur_pts.clear()
                closed_subpath = False

            # Path painting operators
            elif op in ("S", "s", "f", "F", "f*", "B", "B*", "b", "b*"):
                if op in ("s", "b", "b*"):
                    closed_subpath = True
                if len(cur_pts) >= 2:
                    xs = [p[0] for p in cur_pts]
                    ys = [p[1] for p in cur_pts]
                    bw = max(xs) - min(xs)
                    bh = max(ys) - min(ys)
                    is_filled = op in ("f", "F", "f*", "B", "B*", "b", "b*")

                    # Small compact glyph -> inline scatter marker
                    if (
                        (closed_subpath or is_filled)
                        and len(cur_pts) <= 32
                        and 0.25 <= bw <= 24.0
                        and 0.25 <= bh <= 24.0
                    ):
                        cx = 0.5 * (min(xs) + max(xs))
                        cy = 0.5 * (min(ys) + max(ys))
                        sig = (
                            f"inline:p{page_idx}:{round(bw,1)}x{round(bh,1)}:"
                            f"f={fill_col}:s={stroke_col}:op={op}"
                        )
                        marker_clusters[sig].append((cx, cy))
                    elif len(cur_pts) >= min_len and (bw > 12.0 or bh > 12.0):
                        curves.append((f"curve_f={fill_col}_s={stroke_col}", list(cur_pts)))

                cur_pts.clear()
                closed_subpath = False

            # XObject invocation (/Name Do)
            elif op == "Do" and len(operands) == 1:
                xname = str(operands[0])
                if xobjects and xname in xobjects:
                    xobj = xobjects[xname]
                    if hasattr(xobj, "get_object"):
                        xobj = xobj.get_object()
                    subtype = str(xobj.get("/Subtype", ""))
                    if subtype == "/Form":
                        fmat_raw = xobj.get("/Matrix")
                        if fmat_raw and len(fmat_raw) == 6:
                            fmat: PdfMatrix = tuple(_num(v) for v in fmat_raw)  # type: ignore[assignment]
                        else:
                            fmat = PDF_IDENTITY
                        eff_ctm = _pdf_premultiply(fmat, ctm)

                        bbox = xobj.get("/BBox")
                        if bbox and len(bbox) == 4:
                            x0, y0, x1, y1 = (_num(bbox[0]), _num(bbox[1]), _num(bbox[2]), _num(bbox[3]))
                            corners = [
                                _pdf_transform_pt(eff_ctm, x0, y0),
                                _pdf_transform_pt(eff_ctm, x1, y0),
                                _pdf_transform_pt(eff_ctm, x1, y1),
                                _pdf_transform_pt(eff_ctm, x0, y1),
                            ]
                            cxs = [p[0] for p in corners]
                            cys = [p[1] for p in corners]
                            bw = max(cxs) - min(cxs)
                            bh = max(cys) - min(cys)
                            # Small Form XObject -> scatter marker stamp (e.g., Matplotlib /M0 Do)
                            if 0.2 <= bw <= 28.0 and 0.2 <= bh <= 28.0:
                                cx, cy = _pdf_transform_pt(
                                    eff_ctm, 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                                )
                                sig = f"xobj:p{page_idx}:{xname}:f={fill_col}:s={stroke_col}"
                                marker_clusters[sig].append((cx, cy))
                                continue

                        # Larger Form XObject (e.g., embedded figure panel) -> recurse!
                        sub_res = xobj.get("/Resources") or res_dict
                        _walk_stream(xobj, sub_res, eff_ctm, fill_col, stroke_col, depth + 1)

    _walk_stream(contents, page.get("/Resources"), PDF_IDENTITY, "0", "0", depth=0)

    out: list[ExtractedSeries] = []
    for c_idx, (sig, pts) in enumerate(marker_clusters.items()):
        if len(pts) < min_len:
            continue
        arr_x = np.asarray([p[0] for p in pts], dtype=np.float64)
        arr_y = np.asarray([p[1] for p in pts], dtype=np.float64)
        kind_tag = sig.split(":")[0]
        gkey = f"pdf_p{page_idx + 1}_cluster_{c_idx}"
        loc_x = f"page={page_idx + 1} cluster={c_idx} ({kind_tag}, n={len(pts)}) axis=x"
        loc_y = f"page={page_idx + 1} cluster={c_idx} ({kind_tag}, n={len(pts)}) axis=y"
        out.append(
            ExtractedSeries(
                series_id=f"p{page_idx + 1}:c{c_idx}:x",
                source_path="",
                format_type="pdf_vector",
                kind="scatter_x",
                locator=loc_x,
                values=arr_x,
                paired_values=arr_y,
                paired_locator=loc_y,
                group_key=gkey,
            )
        )
        out.append(
            ExtractedSeries(
                series_id=f"p{page_idx + 1}:c{c_idx}:y",
                source_path="",
                format_type="pdf_vector",
                kind="scatter_y",
                locator=loc_y,
                values=arr_y,
                paired_values=arr_x,
                paired_locator=loc_x,
                group_key=gkey,
            )
        )

    for p_idx, (_label, pts) in enumerate(curves):
        if len(pts) < min_len:
            continue
        arr_x = np.asarray([p[0] for p in pts], dtype=np.float64)
        arr_y = np.asarray([p[1] for p in pts], dtype=np.float64)
        gkey = f"pdf_p{page_idx + 1}_curve_{p_idx}"
        loc_x = f"page={page_idx + 1} curve={p_idx} (n={len(pts)}) axis=x"
        loc_y = f"page={page_idx + 1} curve={p_idx} (n={len(pts)}) axis=y"
        out.append(
            ExtractedSeries(
                series_id=f"p{page_idx + 1}:v{p_idx}:x",
                source_path="",
                format_type="pdf_vector",
                kind="curve_x",
                locator=loc_x,
                values=arr_x,
                paired_values=arr_y,
                paired_locator=loc_y,
                group_key=gkey,
            )
        )
        out.append(
            ExtractedSeries(
                series_id=f"p{page_idx + 1}:v{p_idx}:y",
                source_path="",
                format_type="pdf_vector",
                kind="curve_y",
                locator=loc_y,
                values=arr_y,
                paired_values=arr_x,
                paired_locator=loc_x,
                group_key=gkey,
            )
        )

    return out


def extract_pdf_file(path: Path, min_len: int = 6) -> list[ExtractedSeries]:
    """Extract both vector plot sequences (markers & curves) and text tables from a PDF."""
    src = str(path)
    fname = path.name
    results: list[ExtractedSeries] = []

    # 1. Vector graphics pass via ISO 32000-1 CTM ContentStream walker
    reader = PdfReader(src)
    for page_idx, page in enumerate(reader.pages):
        vec_series = _extract_page_vector_primitives(page, reader, page_idx, min_len=min_len)
        for s in vec_series:
            s.source_path = src
            s.series_id = f"{fname}:{s.series_id}"
            results.append(s)

    # 2. Embedded raster figure images inside PDF pages (when vector markers are absent on that page)
    for page_idx, page in enumerate(reader.pages):
        has_page_vec = any(
            s.format_type == "pdf_vector" and s.locator.startswith(f"page={page_idx + 1} ")
            for s in results
        )
        if has_page_vec:
            continue
        try:
            for img_idx, img_file in enumerate(page.images):
                ras_series = extract_raster_from_bytes(
                    img_file.data,
                    source_path=src,
                    image_label=f"page={page_idx + 1} img={img_idx}",
                )
                for rs in ras_series:
                    rs.format_type = "pdf_raster"
                    results.append(rs)
        except Exception:
            pass

    # 3. Typeset text tables pass via pdfplumber (bordered) + three-line borderless table fallback
    try:
        with pdfplumber.open(src) as pdf:
            for page_idx, ppage in enumerate(pdf.pages):
                tables = ppage.extract_tables() or []
                added_on_page = 0
                for t_idx, rows in enumerate(tables):
                    if rows:
                        extracted_t = rows_to_series(
                            rows,
                            src,
                            "pdf_table",
                            table_label=f"page={page_idx + 1} table={t_idx}",
                            min_len=min_len,
                        )
                        added_on_page += len(extracted_t)
                        results.extend(extracted_t)

                if added_on_page == 0 and page_idx < len(reader.pages):
                    raw_txt = reader.pages[page_idx].extract_text() or ""
                    if "table" in raw_txt.lower():
                        tok_rows = [
                            ln.split()
                            for ln in raw_txt.splitlines()
                            if len(ln.split()) >= 3
                        ]
                        if len(tok_rows) >= min_len:
                            results.extend(
                                rows_to_series(
                                    tok_rows,
                                    src,
                                    "pdf_table",
                                    table_label=f"page={page_idx + 1} three_line_table",
                                    min_len=min_len,
                                )
                            )
    except Exception:
        # Gracefully continue with vector series if a malformed font table trips pdfminer
        pass

    return results
