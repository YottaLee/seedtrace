"""Pure-Python PDF vector graphic (Form XObject stamps, inline markers, curves) and table extractor."""

from __future__ import annotations

from collections import defaultdict
import io
from pathlib import Path
import re
from typing import Any

import numpy as np
import pdfplumber
from PIL import Image
from pypdf import PdfReader
from pypdf.generic import ContentStream
from pypdf.generic._image_xobject import _xobj_to_image

from seedtrace.extractors.raster_scatter import extract_raster_image_obj
from seedtrace.extractors.tabular import rows_to_series
from seedtrace.models import ExtractedSeries

_PDF_NUM_TOK_RE = re.compile(
    r"^[+-−]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-−]?\d+)?(?:±[+-−]?\d+\.?\d*)?%?$"
)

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
) -> tuple[list[ExtractedSeries], int, int]:
    """Walk a PDF page's ContentStream with full CTM stack, Form XObject handling, and table rule counts."""
    contents = page.get_contents()
    if contents is None:
        return [], 0, 0

    marker_clusters: dict[str, list[tuple[float, float]]] = defaultdict(list)
    curves: list[tuple[str, list[tuple[float, float]]]] = []
    rule_counts = [0, 0]  # [horiz_rules, vert_rules]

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

                    if bw >= 65.0 and bh <= 3.5:
                        rule_counts[0] += 1
                    elif bh >= 30.0 and bw <= 3.5:
                        rule_counts[1] += 1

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

    return out, rule_counts[0], rule_counts[1]


def _decode_pdf_image_fast(xobj: Any, w: int, h: int) -> Image.Image | None:
    """Decode common DCTDecode and FlateDecode PDF /Image XObjects directly to PIL without pypdf's PNG re-encode."""
    has_smask = "/SMask" in xobj or "/Mask" in xobj
    flt = xobj.get("/Filter")
    if isinstance(flt, list) and len(flt) == 1:
        flt = flt[0]
    flt_str = str(flt) if flt is not None else ""

    # 1. Embedded JPEG (/DCTDecode): open compressed stream directly and use libjpeg 1/2..1/8 DCT draft scaling
    if not has_smask and flt_str == "/DCTDecode":
        raw_jpeg = getattr(xobj, "_data", None)
        if isinstance(raw_jpeg, (bytes, bytearray)) and len(raw_jpeg) > 16:
            try:
                im = Image.open(io.BytesIO(raw_jpeg))
                if max(w, h) > 1500:
                    im.draft("RGB", (1150, 1150))
                im.load()
                return im
            except Exception:
                pass

    # 2. Unpredicted 8-bit FlateDecode (RGB, Gray, or Indexed palette): wrap raw decompressed buffer directly
    if not has_smask and flt_str == "/FlateDecode" and "/DecodeParms" not in xobj:
        bpc = int(xobj.get("/BitsPerComponent", 8) or 8)
        if bpc == 8:
            try:
                raw_pcm = xobj.get_data()
                cs = xobj.get("/ColorSpace")
                if hasattr(cs, "get_object"):
                    cs = cs.get_object()
                if len(raw_pcm) == w * h * 3:
                    return Image.frombytes("RGB", (w, h), raw_pcm)
                if len(raw_pcm) == w * h:
                    if isinstance(cs, list) and len(cs) >= 4 and str(cs[0]) == "/Indexed":
                        lut_obj = cs[3].get_object() if hasattr(cs[3], "get_object") else cs[3]
                        lut_bytes = (
                            lut_obj.get_data()
                            if hasattr(lut_obj, "get_data")
                            else (bytes(lut_obj) if isinstance(lut_obj, (bytes, bytearray)) else str(lut_obj).encode("latin1"))
                        )
                        if len(lut_bytes) >= 3:
                            im_p = Image.frombytes("P", (w, h), raw_pcm)
                            im_p.putpalette(lut_bytes[:768])
                            return im_p
                    else:
                        return Image.frombytes("L", (w, h), raw_pcm)
            except Exception:
                pass

    # 3. General fallback (SMask, PNG predictors, JPXDecode, 1/2/4-bit streams)
    _ext, img_bytes, pil_im = _xobj_to_image(xobj)
    if pil_im is not None:
        return pil_im
    if img_bytes:
        im_fb = Image.open(io.BytesIO(img_bytes))
        im_fb.load()
        return im_fb
    return None


def _extract_page_candidate_rasters(
    page: Any,
    source_path: str,
    page_idx: int,
) -> list[ExtractedSeries]:
    """Inspect PDF /Image XObject headers first, skipping icons, thin strips, masks, and >22MP photos without stream decompression."""
    results: list[ExtractedSeries] = []
    seen_ids: set[int] = set()
    img_counter = 0

    def _walk_resources(res_obj: Any, depth: int = 0) -> None:
        nonlocal img_counter
        if depth > 6 or not res_obj:
            return
        try:
            res_dict = res_obj.get_object() if hasattr(res_obj, "get_object") else res_obj
            xobjects = res_dict.get("/XObject")
            if not xobjects:
                return
            if hasattr(xobjects, "get_object"):
                xobjects = xobjects.get_object()
        except Exception:
            return

        for _xname, raw_ref in xobjects.items():
            try:
                obj_key = id(raw_ref)
                xobj = raw_ref.get_object() if hasattr(raw_ref, "get_object") else raw_ref
                obj_id = id(xobj)
                if obj_id in seen_ids or obj_key in seen_ids:
                    continue
                seen_ids.add(obj_id)
                seen_ids.add(obj_key)

                subtype = str(xobj.get("/Subtype", ""))
                if subtype == "/Form":
                    _walk_resources(xobj.get("/Resources"), depth + 1)
                    continue
                if subtype != "/Image":
                    continue
                if bool(xobj.get("/ImageMask", False)):
                    continue

                w = int(xobj.get("/Width", 0) or 0)
                h = int(xobj.get("/Height", 0) or 0)
                if w < 120 or h < 120:
                    continue
                if max(w, h) > 5.0 * min(w, h):
                    continue
                if w * h > 22_000_000:
                    continue

                cur_idx = img_counter
                img_counter += 1
                pil_im = _decode_pdf_image_fast(xobj, w, h)
                if pil_im is None:
                    continue
                ras_series = extract_raster_image_obj(
                    pil_im,
                    source_path=source_path,
                    image_label=f"page={page_idx + 1} img={cur_idx}",
                    native_pixels=w * h,
                )

                for rs in ras_series:
                    rs.format_type = "pdf_raster"
                    results.append(rs)
            except Exception:
                continue

    _walk_resources(page.get("/Resources"), depth=0)
    return results


def _page_may_contain_table(
    raw_txt: str,
    h_rules: int,
    v_rules: int,
    min_len: int,
    has_vector_plots: bool = False,
) -> tuple[bool, bool]:
    """Fast text + vector-ruling screen so pdfplumber only parses pages with plausible numeric tables."""
    if not raw_txt:
        return False, False

    txt_low = raw_txt.lower()
    has_kw = ("table" in txt_low) or ("tab." in txt_low)

    multi_num_rows = 0
    consec_multi = 0
    max_consec_multi = 0
    gap_budget = 0
    solo_num_lines = 0
    for ln in raw_txt.splitlines():
        toks = ln.split()
        if not toks:
            continue
        n_num = 0
        n_long_alpha = 0
        for t in toks:
            cleaned = t.strip(",;()[]")
            if cleaned and _PDF_NUM_TOK_RE.match(cleaned):
                n_num += 1
            elif len(cleaned) >= 4 and cleaned.isalpha():
                n_long_alpha += 1
        if n_num >= 2 and n_num >= n_long_alpha:
            multi_num_rows += 1
            consec_multi += 1
            gap_budget = 1
            if consec_multi > max_consec_multi:
                max_consec_multi = consec_multi
        else:
            if len(toks) == 1 and n_num == 1:
                solo_num_lines += 1
            if gap_budget > 0:
                gap_budget -= 1
            else:
                consec_multi = 0

    # Titled tables ("Table 1", "Extended Data Table")
    if has_kw and (multi_num_rows >= 2 or solo_num_lines >= 2 * min_len):
        return True, has_kw
    # Untitled tables require consecutive multi-number rows (distinguishing table rows from scattered subplot X-axes)
    if max_consec_multi >= max(4, min_len - 1):
        return True, has_kw
    if not has_vector_plots and h_rules >= 4 and v_rules >= 3 and (
        multi_num_rows >= 2 or solo_num_lines >= 2 * min_len
    ):
        return True, has_kw
    return False, has_kw


def extract_pdf_file(path: Path, min_len: int = 6) -> list[ExtractedSeries]:
    """Extract vector plot sequences (markers & curves), embedded scatter rasters, and text tables from a PDF."""
    src = str(path)
    fname = path.name
    results: list[ExtractedSeries] = []

    # 1. Vector graphics pass via ISO 32000-1 CTM ContentStream walker + per-page rule hints
    reader = PdfReader(src)
    page_has_vec: list[bool] = []
    page_rules: list[tuple[int, int]] = []
    for page_idx, page in enumerate(reader.pages):
        vec_series, h_rules, v_rules = _extract_page_vector_primitives(
            page, reader, page_idx, min_len=min_len
        )
        page_has_vec.append(bool(vec_series))
        page_rules.append((h_rules, v_rules))
        for s in vec_series:
            s.source_path = src
            s.series_id = f"{fname}:{s.series_id}"
            results.append(s)

    # 2. Embedded raster figure images inside PDF pages (only when vector series are absent & header matches 2D plot geometry)
    for page_idx, page in enumerate(reader.pages):
        if page_has_vec[page_idx]:
            continue
        results.extend(_extract_page_candidate_rasters(page, src, page_idx))

    # 3. On-demand typeset text tables pass: pre-screen pages via pypdf text + vector rule counts
    candidate_table_pages: list[tuple[int, str, bool]] = []
    for page_idx, page in enumerate(reader.pages):
        try:
            raw_txt = page.extract_text() or ""
        except Exception:
            raw_txt = ""
        h_r, v_r = page_rules[page_idx]
        may_have_tbl, has_kw = _page_may_contain_table(
            raw_txt, h_r, v_r, min_len, has_vector_plots=page_has_vec[page_idx]
        )
        if may_have_tbl:
            candidate_table_pages.append((page_idx, raw_txt, has_kw))

    if candidate_table_pages:
        try:
            with pdfplumber.open(src) as pdf:
                n_ppages = len(pdf.pages)
                for page_idx, raw_txt, has_kw in candidate_table_pages:
                    if page_idx >= n_ppages:
                        continue
                    tables = pdf.pages[page_idx].extract_tables() or []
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

                    if added_on_page == 0 and has_kw:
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
