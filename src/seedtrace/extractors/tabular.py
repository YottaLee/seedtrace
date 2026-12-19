"""Tabular and spreadsheet series extractors (CSV/TSV, Excel, JSON, HTML/XML, Markdown, DOCX)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import re
from typing import Any

from docx import Document
from lxml import etree, html
import numpy as np
import openpyxl

from seedtrace.models import ExtractedSeries

_UNICODE_MINUS_TABLE = str.maketrans(
    {
        "\u2212": "-",  # Unicode minus −
        "\u2013": "-",  # en-dash –
        "\u2014": "-",  # em-dash —
        "\uff0d": "-",  # fullwidth minus
    }
)

_PLUS_MINUS_RE = re.compile(
    r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(?:±|\+/-|\+-)\s*"
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*%?\s*$"
)
_PAREN_ERR_RE = re.compile(
    r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*\(\s*"
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*\)\s*$"
)
_PLAIN_NUM_RE = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*%?\s*$")
_SUMMARY_LABEL_RE = re.compile(
    r"^\s*(?:average|avg\.?|av\.?|mean|sd|s\.d\.|std|stdev|se|s\.e\.|sem|total|sum|median|iqr|min|max|minimum|maximum|variance)\s*$",
    re.IGNORECASE,
)


def _is_summary_row(row: list[Any], max_check_cols: int = 16) -> bool:
    """Return True if a row carries a summary statistic label (e.g., 'average', 'SD', 'mean')."""
    for cell in row[:max_check_cols]:
        if cell is None or isinstance(cell, (int, float, bool, np.number)):
            continue
        s = str(cell).strip()
        if s and _SUMMARY_LABEL_RE.match(s):
            return True
    return False


def _decimal_places_of_token(tok: str) -> int | None:
    s = tok.strip()
    if "e" in s.lower():
        return None
    if "." not in s:
        return 0
    frac = s.split(".", 1)[1]
    return len(frac)


def parse_numeric_cell(raw: Any) -> tuple[float | None, float | None, int | None, int | None]:
    """Parse a cell into `(primary_val, secondary_uncertainty_val, dec1, dec2)`."""
    if raw is None or isinstance(raw, bool):
        return None, None, None, None
    if isinstance(raw, (int, np.integer)):
        return float(raw), None, 0, None
    if isinstance(raw, (float, np.floating)):
        val = float(raw)
        return (val, None, None, None) if np.isfinite(val) else (None, None, None, None)

    text = str(raw).translate(_UNICODE_MINUS_TABLE).strip()
    if not text:
        return None, None, None, None

    # Strip thousands separators when unambiguous (e.g., 1,234.56)
    if "," in text and re.match(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$", text):
        text = text.replace(",", "")

    m_pm = _PLUS_MINUS_RE.match(text)
    if m_pm:
        t1, t2 = m_pm.group(1), m_pm.group(2)
        return float(t1), float(t2), _decimal_places_of_token(t1), _decimal_places_of_token(t2)

    m_par = _PAREN_ERR_RE.match(text)
    if m_par:
        t1, t2 = m_par.group(1), m_par.group(2)
        return float(t1), float(t2), _decimal_places_of_token(t1), _decimal_places_of_token(t2)

    m_num = _PLAIN_NUM_RE.match(text)
    if m_num:
        t1 = m_num.group(1)
        val = float(t1)
        if np.isfinite(val):
            return val, None, _decimal_places_of_token(t1), None
    return None, None, None, None


def rows_to_series(
    rows: list[list[Any]],
    source_path: str,
    format_type: str,
    table_label: str,
    min_len: int = 6,
) -> list[ExtractedSeries]:
    """Convert a 2D grid of raw table cells into column (and wide-row) ExtractedSeries."""
    if not rows:
        return []

    max_cols = max((len(r) for r in rows), default=0)
    if max_cols == 0:
        return []

    padded = [list(r) + [None] * (max_cols - len(r)) for r in rows]

    # Detect header row if row 0 is mostly non-numeric strings while row 1+ has numbers
    headers: list[str] = [f"col_{j}" for j in range(max_cols)]
    data_start = 0
    if len(padded) >= 2:
        row0_nums = sum(1 for c in padded[0] if parse_numeric_cell(c)[0] is not None)
        row1_nums = sum(1 for c in padded[1] if parse_numeric_cell(c)[0] is not None)
        if row0_nums == 0 and row1_nums >= 1:
            headers = [
                str(c).strip() if (c is not None and str(c).strip()) else f"col_{j}"
                for j, c in enumerate(padded[0])
            ]
            data_start = 1

    body = padded[data_start:]
    if len(body) < min_len and max_cols < min_len:
        return []

    results: list[ExtractedSeries] = []
    group_key = f"{table_label}"

    # Track extracted primary columns by row-mask signature so adjacent columns can pair for trend pass
    col_records: list[tuple[tuple[int, ...], np.ndarray, str]] = []
    summary_flags = [_is_summary_row(r, max_cols) for r in body]

    def _emit_primary_col(
        vals: list[float],
        rows_idx: list[int],
        decs: list[int],
        col_idx: int,
        label_name: str,
        sid_suffix: str,
    ) -> None:
        arr = np.asarray(vals, dtype=np.float64)
        row_sig = tuple(rows_idx)
        dec_hint = max(decs) if decs else None
        locator = f"{table_label} col={col_idx} ({label_name})"

        paired_arr: np.ndarray | None = None
        paired_loc: str | None = None
        best_abs_r = -1.0
        arr_std = float(np.std(arr))
        for prev_sig, prev_arr, prev_loc in reversed(col_records):
            if prev_sig == row_sig and prev_arr.shape == arr.shape:
                prev_std = float(np.std(prev_arr))
                if arr_std > 1e-12 and prev_std > 1e-12:
                    r_val = abs(
                        float(np.dot(arr - np.mean(arr), prev_arr - np.mean(prev_arr)))
                        / (arr.shape[0] * arr_std * prev_std)
                    )
                else:
                    r_val = 0.0
                if r_val > best_abs_r:
                    best_abs_r = r_val
                    paired_arr = prev_arr
                    paired_loc = prev_loc

        sid = f"{Path(source_path).name}:{table_label}:{sid_suffix}"
        results.append(
            ExtractedSeries(
                series_id=sid,
                source_path=source_path,
                format_type=format_type,
                kind="table_column",
                locator=locator,
                values=arr,
                paired_values=paired_arr,
                paired_locator=paired_loc,
                decimal_places=dec_hint,
                group_key=group_key,
            )
        )
        col_records.append((row_sig, arr, locator))

    if len(body) >= min_len:
        for col_idx in range(max_cols):
            col_name = headers[col_idx]
            prim_vals: list[float] = []
            prim_rows: list[int] = []
            prim_decs: list[int] = []

            sec_vals: list[float] = []
            sec_decs: list[int] = []

            # Also segment multi-section sheets split by mid-column string sub-headers or summary rows
            segments: list[tuple[str, list[float], list[int], list[int]]] = []
            seg_hdr = col_name
            seg_vals: list[float] = []
            seg_rows: list[int] = []
            seg_decs: list[int] = []

            for r_idx, row in enumerate(body):
                if summary_flags[r_idx]:
                    if len(seg_vals) >= min_len:
                        segments.append((seg_hdr, seg_vals, seg_rows, seg_decs))
                    seg_vals, seg_rows, seg_decs = [], [], []
                    continue

                raw_cell = row[col_idx]
                v1, v2, d1, d2 = parse_numeric_cell(raw_cell)
                if v1 is not None and np.isfinite(v1):
                    prim_vals.append(v1)
                    prim_rows.append(r_idx)
                    seg_vals.append(v1)
                    seg_rows.append(r_idx)
                    if d1 is not None and d1 > 0:
                        prim_decs.append(d1)
                        seg_decs.append(d1)
                else:
                    cell_txt = str(raw_cell).strip() if raw_cell is not None else ""
                    if cell_txt and not cell_txt.startswith("#"):
                        if len(seg_vals) >= min_len:
                            segments.append((seg_hdr, seg_vals, seg_rows, seg_decs))
                        seg_hdr = f"{col_name}/{cell_txt}" if col_name != f"col_{col_idx}" else cell_txt
                        seg_vals, seg_rows, seg_decs = [], [], []
                    elif not cell_txt and len(seg_vals) >= min_len:
                        # Blank cell break inside a multi-block column
                        segments.append((seg_hdr, seg_vals, seg_rows, seg_decs))
                        seg_vals, seg_rows, seg_decs = [], [], []

                if v2 is not None and np.isfinite(v2):
                    sec_vals.append(v2)
                    if d2 is not None and d2 > 0:
                        sec_decs.append(d2)

            if len(seg_vals) >= min_len:
                segments.append((seg_hdr, seg_vals, seg_rows, seg_decs))

            if len(segments) >= 2:
                for s_i, (shdr, svals, srows, sdecs) in enumerate(segments):
                    _emit_primary_col(
                        svals,
                        srows,
                        sdecs,
                        col_idx,
                        f"{shdr} [rows {srows[0]+1}..{srows[-1]+1}]",
                        f"c{col_idx}_s{s_i}",
                    )
            elif len(prim_vals) >= min_len:
                _emit_primary_col(prim_vals, prim_rows, prim_decs, col_idx, col_name, f"c{col_idx}")

            if len(sec_vals) >= min_len:
                arr_sec = np.asarray(sec_vals, dtype=np.float64)
                dec_sec = max(sec_decs) if sec_decs else None
                locator_sec = f"{table_label} col={col_idx} ({col_name} ±uncertainty)"
                sid_sec = f"{Path(source_path).name}:{table_label}:c{col_idx}_err"
                results.append(
                    ExtractedSeries(
                        series_id=sid_sec,
                        source_path=source_path,
                        format_type=format_type,
                        kind="table_column",
                        locator=locator_sec,
                        values=arr_sec,
                        decimal_places=dec_sec,
                        group_key=group_key,
                    )
                )

    # Extract wide horizontal rows only on genuine short/wide tables (prevents O(N_rows) explosion on tall surveys/spectra)
    if max_cols >= max(8, min_len) and len(body) <= max(24, 2 * max_cols):
        for r_idx, row in enumerate(padded):
            r_vals: list[float] = []
            r_decs: list[int] = []
            row_label = str(row[0]).strip() if row[0] is not None else f"row_{r_idx}"
            for cell in row:
                v1, _, d1, _ = parse_numeric_cell(cell)
                if v1 is not None and np.isfinite(v1):
                    r_vals.append(v1)
                    if d1 is not None and d1 > 0:
                        r_decs.append(d1)
            if len(r_vals) >= max(8, min_len):
                results.append(
                    ExtractedSeries(
                        series_id=f"{Path(source_path).name}:{table_label}:r{r_idx}",
                        source_path=source_path,
                        format_type=format_type,
                        kind="table_row",
                        locator=f"{table_label} row={r_idx} ({row_label[:32]})",
                        values=np.asarray(r_vals, dtype=np.float64),
                        decimal_places=max(r_decs) if r_decs else None,
                        group_key=f"{group_key}:rows",
                    )
                )

    return results


def extract_delimited_file(path: Path) -> list[ExtractedSeries]:
    """Extract numeric series from CSV, TSV, semicolon, or whitespace-delimited text files."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return []

    ext = path.suffix.lower()
    sample = "\n".join(lines[:25])
    rows: list[list[str]]
    if ext == ".tsv" or ("\t" in sample and sample.count("\t") >= len(lines[:10])):
        rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter="\t"))
        fmt = "tsv"
    elif "," in sample or ";" in sample:
        delim = "," if sample.count(",") >= sample.count(";") else ";"
        rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=delim))
        fmt = "csv"
    else:
        rows = [ln.split() for ln in lines]
        fmt = "txt"

    return rows_to_series(rows, str(path), fmt, table_label="table0")


def extract_excel_file(path: Path) -> list[ExtractedSeries]:
    """Extract numeric series from all worksheets in an .xlsx/.xlsm workbook."""
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    series: list[ExtractedSeries] = []
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = [list(r) for r in ws.iter_rows(values_only=True)]
            # Split vertically stacked sub-tables separated by blank rows
            blocks: list[list[list[Any]]] = []
            cur_block: list[list[Any]] = []
            for r in rows:
                if any(c is not None and str(c).strip() != "" for c in r):
                    cur_block.append(r)
                elif cur_block:
                    blocks.append(cur_block)
                    cur_block = []
            if cur_block:
                blocks.append(cur_block)

            if len(blocks) == 1:
                series.extend(
                    rows_to_series(
                        blocks[0],
                        str(path),
                        "xlsx",
                        table_label=f"sheet={sheet_name}",
                    )
                )
            elif len(blocks) >= 2:
                for b_idx, blk in enumerate(blocks):
                    series.extend(
                        rows_to_series(
                            blk,
                            str(path),
                            "xlsx",
                            table_label=f"sheet={sheet_name}:block{b_idx}",
                        )
                    )
    finally:
        wb.close()
    return series


def extract_json_file(path: Path) -> list[ExtractedSeries]:
    """Extract numeric series from JSON arrays, column dicts, or record lists."""
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    out: list[ExtractedSeries] = []
    src = str(path)

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            # Dict of equal-length numeric arrays -> treat as table so columns pair up
            array_items = {
                k: v
                for k, v in node.items()
                if isinstance(v, list) and len(v) >= 6 and all(isinstance(x, (int, float)) for x in v)
            }
            if array_items:
                keys = list(array_items.keys())
                prev_arr: np.ndarray | None = None
                prev_loc: str | None = None
                for k in keys:
                    arr = np.asarray(array_items[k], dtype=np.float64)
                    loc = f"{prefix}.{k}" if prefix else k
                    out.append(
                        ExtractedSeries(
                            series_id=f"{path.name}:{loc}",
                            source_path=src,
                            format_type="json",
                            kind="table_column",
                            locator=loc,
                            values=arr,
                            paired_values=prev_arr if (prev_arr is not None and prev_arr.shape == arr.shape) else None,
                            paired_locator=prev_loc if (prev_arr is not None and prev_arr.shape == arr.shape) else None,
                            group_key=prefix or "root",
                        )
                    )
                    prev_arr = arr
                    prev_loc = loc
            for k, v in node.items():
                if k not in array_items:
                    _walk(v, f"{prefix}.{k}" if prefix else str(k))
        elif isinstance(node, list) and node:
            if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in node):
                if len(node) >= 6:
                    loc = prefix or "root_array"
                    out.append(
                        ExtractedSeries(
                            series_id=f"{path.name}:{loc}",
                            source_path=src,
                            format_type="json",
                            kind="table_column",
                            locator=loc,
                            values=np.asarray(node, dtype=np.float64),
                            group_key=prefix or "root",
                        )
                    )
            elif all(isinstance(x, dict) for x in node):
                cols: list[str] = []
                for item in node[:20]:
                    for k in item.keys():
                        if k not in cols:
                            cols.append(str(k))
                rows = [cols] + [[item.get(c) for c in cols] for item in node]
                out.extend(rows_to_series(rows, src, "json", table_label=prefix or "records"))
            elif all(isinstance(x, list) for x in node):
                out.extend(rows_to_series(node, src, "json", table_label=prefix or "matrix"))

    _walk(data, "")
    return out


def extract_html_or_xml_tables(path: Path) -> list[ExtractedSeries]:
    """Extract tables from HTML, XML, or JATS (.nxml) manuscripts."""
    raw_bytes = path.read_bytes()
    ext = path.suffix.lower()
    out: list[ExtractedSeries] = []
    if ext in {".xml", ".nxml"}:
        parser = etree.XMLParser(recover=True, resolve_entities=False)
        root = etree.fromstring(raw_bytes, parser=parser)
        tables = root.xpath("//*[local-name()='table']")
        fmt = "xml"
    else:
        root = html.fromstring(raw_bytes)
        tables = root.xpath("//table")
        fmt = "html"

    for t_idx, tbl in enumerate(tables):
        rows: list[list[str]] = []
        for tr in tbl.xpath(".//*[local-name()='tr']"):
            cells = tr.xpath("./*[local-name()='th' or local-name()='td']")
            if cells:
                rows.append(["".join(c.itertext()).strip() for c in cells])
        if rows:
            out.extend(rows_to_series(rows, str(path), fmt, table_label=f"table{t_idx}"))
    return out


def extract_markdown_tables(path: Path) -> list[ExtractedSeries]:
    """Extract pipe-delimited tables from Markdown documents."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    blocks: list[list[list[str]]] = []
    cur: list[list[str]] = []

    sep_re = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")
    for ln in lines:
        if "|" in ln:
            if sep_re.match(ln):
                continue
            stripped = ln.strip().strip("|")
            cells = [c.strip() for c in stripped.split("|")]
            if len(cells) >= 2:
                cur.append(cells)
                continue
        if cur:
            if len(cur) >= 3:
                blocks.append(cur)
            cur = []
    if len(cur) >= 3:
        blocks.append(cur)

    out: list[ExtractedSeries] = []
    for idx, rows in enumerate(blocks):
        out.extend(rows_to_series(rows, str(path), "markdown", table_label=f"md_table{idx}"))
    return out


def extract_docx_tables(path: Path) -> list[ExtractedSeries]:
    """Extract numeric series from Word (.docx) tables."""
    doc = Document(str(path))
    out: list[ExtractedSeries] = []
    for idx, tbl in enumerate(doc.tables):
        rows = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
        if rows:
            out.extend(rows_to_series(rows, str(path), "docx", table_label=f"docx_table{idx}"))
    return out
