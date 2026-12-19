"""Extractors for statistical software packages (.dta, .sav, .por, .sas7bdat, .xpt, .rds, .rda, .mat, .npy/.npz) and LaTeX (.tex)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import h5py
import numpy as np
from scipy.io import loadmat

from seedtrace.extractors.tabular import rows_to_series
from seedtrace.models import ExtractedSeries

_LATEX_TABULAR_RE = re.compile(
    r"\\begin\{(tabular\*?|tabularx|longtable)\}(?:\[[^\]]*\])?(?:\{[^}]*\})?(.*?)\\end\{\1\}",
    re.DOTALL,
)
_PGFPLOTS_COORDS_RE = re.compile(
    r"\\addplot[^;]*?coordinates\s*\{([^}]*)\}",
    re.DOTALL,
)
_COORD_PAIR_RE = re.compile(
    r"\(\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*,\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*\)"
)
_LATEX_CMD_WRAP_RE = re.compile(r"\\[a-zA-Z]+\*?\s*\{([^{}]*)\}")


def _column_dict_to_series(
    col_map: dict[str, Any],
    source_path: str,
    format_type: str,
    table_label: str,
    min_len: int = 6,
) -> list[ExtractedSeries]:
    """Convert `{col_name: sequence}` from pyreadstat/pyreadr into paired ExtractedSeries."""
    out: list[ExtractedSeries] = []
    fname = Path(source_path).name
    prev_cols: list[tuple[np.ndarray, str]] = []

    for c_idx, (col_name, raw_vals) in enumerate(col_map.items()):
        try:
            arr_obj = np.asarray(raw_vals)
        except Exception:
            continue
        if arr_obj.ndim != 1 or arr_obj.shape[0] < min_len:
            continue
        if arr_obj.dtype.kind in ("b", "U", "S", "O"):
            # Attempt numeric coercion only for object columns holding floats/ints
            if arr_obj.dtype.kind == "O":
                cleaned: list[float] = []
                for v in arr_obj:
                    if isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
                        fv = float(v)
                        if np.isfinite(fv):
                            cleaned.append(fv)
                if len(cleaned) < min_len:
                    continue
                arr = np.asarray(cleaned, dtype=np.float64)
            else:
                continue
        else:
            arr = arr_obj.astype(np.float64, copy=False)
            finite_mask = np.isfinite(arr)
            if int(np.sum(finite_mask)) < min_len:
                continue
            if not np.all(finite_mask):
                arr = arr[finite_mask]

        loc = f"{table_label} col={c_idx} ({col_name})"
        paired_arr: np.ndarray | None = None
        paired_loc: str | None = None
        best_r = -1.0
        sy = float(np.std(arr))
        for p_arr, p_loc in prev_cols:
            if p_arr.shape == arr.shape:
                sx = float(np.std(p_arr))
                if sy > 1e-12 and sx > 1e-12:
                    rv = abs(float(np.dot(arr - np.mean(arr), p_arr - np.mean(p_arr))) / (arr.shape[0] * sy * sx))
                else:
                    rv = 0.0
                if rv > best_r:
                    best_r = rv
                    paired_arr = p_arr
                    paired_loc = p_loc

        out.append(
            ExtractedSeries(
                series_id=f"{fname}:{table_label}:c{c_idx}",
                source_path=source_path,
                format_type=format_type,
                kind="table_column",
                locator=loc,
                values=arr,
                paired_values=paired_arr,
                paired_locator=paired_loc,
                group_key=table_label,
            )
        )
        prev_cols.append((arr, loc))
    return out


def _array_to_series(
    arr_raw: np.ndarray,
    source_path: str,
    format_type: str,
    var_name: str,
    min_len: int = 6,
) -> list[ExtractedSeries]:
    """Extract 1D or 2D matrix columns/rows from a numeric ndarray (MATLAB / R / NumPy)."""
    if not isinstance(arr_raw, np.ndarray) or arr_raw.dtype.kind not in ("i", "u", "f"):
        return []
    arr = np.squeeze(arr_raw.astype(np.float64, copy=False))
    fname = Path(source_path).name
    out: list[ExtractedSeries] = []

    if arr.ndim == 1:
        finite = arr[np.isfinite(arr)]
        if finite.shape[0] >= min_len:
            out.append(
                ExtractedSeries(
                    series_id=f"{fname}:{var_name}",
                    source_path=source_path,
                    format_type=format_type,
                    kind="table_column",
                    locator=f"var={var_name} (n={finite.shape[0]})",
                    values=finite,
                    group_key=var_name,
                )
            )
    elif arr.ndim == 2:
        nrows, ncols = arr.shape
        if nrows >= min_len and ncols <= 256:
            col_map = {f"{var_name}[:,{j}]": arr[:, j] for j in range(ncols)}
            out.extend(_column_dict_to_series(col_map, source_path, format_type, f"var={var_name}", min_len))
        if ncols >= max(8, min_len) and nrows <= 64:
            for i in range(nrows):
                row_v = arr[i, :]
                row_f = row_v[np.isfinite(row_v)]
                if row_f.shape[0] >= min_len:
                    out.append(
                        ExtractedSeries(
                            series_id=f"{fname}:{var_name}:r{i}",
                            source_path=source_path,
                            format_type=format_type,
                            kind="table_row",
                            locator=f"var={var_name}[{i},:] (n={row_f.shape[0]})",
                            values=row_f,
                            group_key=f"{var_name}:rows",
                        )
                    )
    return out


def extract_readstat_file(path: Path, min_len: int = 6) -> list[ExtractedSeries]:
    """Extract numeric columns from Stata (.dta), SPSS (.sav/.zsav/.por), and SAS (.sas7bdat/.xpt)."""
    import pyreadstat

    ext = path.suffix.lower()
    if ext == ".dta":
        reader_fn, fmt = pyreadstat.read_dta, "stata_dta"
    elif ext in {".sav", ".zsav"}:
        reader_fn, fmt = pyreadstat.read_sav, "spss_sav"
    elif ext == ".por":
        reader_fn, fmt = pyreadstat.read_por, "spss_por"
    elif ext == ".sas7bdat":
        reader_fn, fmt = pyreadstat.read_sas7bdat, "sas7bdat"
    elif ext == ".xpt":
        reader_fn, fmt = pyreadstat.read_xport, "sas_xpt"
    else:
        return []

    data_dict, _meta = reader_fn(str(path), output_format="dict")
    return _column_dict_to_series(data_dict, str(path), fmt, table_label="dataset", min_len=min_len)


def extract_r_data_file(path: Path, min_len: int = 6) -> list[ExtractedSeries]:
    """Extract frames and vectors from R .rds, .rda, and .RData files via pyreadr."""
    import pyreadr

    res = pyreadr.read_r(str(path))
    out: list[ExtractedSeries] = []
    src = str(path)
    for idx, (obj_name, obj_val) in enumerate(res.items()):
        label = obj_name or f"r_obj_{idx}"
        if hasattr(obj_val, "to_dict"):
            col_dict = {str(c): obj_val[c].to_numpy() for c in obj_val.columns}
            out.extend(_column_dict_to_series(col_dict, src, "rdata", table_label=label, min_len=min_len))
        elif isinstance(obj_val, np.ndarray):
            out.extend(_array_to_series(obj_val, src, "rdata", var_name=label, min_len=min_len))
    return out


def extract_mat_file(path: Path, min_len: int = 6) -> list[ExtractedSeries]:
    """Extract numeric arrays from MATLAB v4/v5 (.mat via SciPy) and v7.3 HDF5 (.mat via h5py)."""
    src = str(path)
    out: list[ExtractedSeries] = []
    try:
        mdict = loadmat(src, squeeze_me=False, struct_as_record=False)

        def _walk_mat(val: Any, prefix: str, depth: int = 0) -> None:
            if depth > 5:
                return
            if isinstance(val, np.ndarray):
                if val.dtype.kind in ("i", "u", "f"):
                    out.extend(_array_to_series(val, src, "mat", var_name=prefix, min_len=min_len))
                elif val.dtype.kind == "O":
                    for idx, elem in enumerate(val.flat[:64]):
                        _walk_mat(elem, f"{prefix}[{idx}]", depth + 1)
            elif hasattr(val, "_fieldnames"):
                for fname in getattr(val, "_fieldnames", []):
                    _walk_mat(getattr(val, fname), f"{prefix}.{fname}", depth + 1)

        for k, v in mdict.items():
            if not k.startswith("__"):
                _walk_mat(v, k)
        return out
    except (NotImplementedError, ValueError, OSError):
        pass

    # MATLAB v7.3 HDF5 fallback
    with h5py.File(src, "r") as hf:
        def _visit(name: str, obj: Any) -> None:
            if name.startswith("#refs#"):
                return
            if isinstance(obj, h5py.Dataset) and obj.dtype.kind in ("i", "u", "f"):
                if obj.size <= 10_000_000:
                    arr = np.asarray(obj[()])
                    # MATLAB HDF5 stores matrices transposed relative to column-major MATLAB order
                    if arr.ndim == 2:
                        arr = arr.T
                    out.extend(_array_to_series(arr, src, "mat_v73", var_name=name, min_len=min_len))

        hf.visititems(_visit)
    return out


def extract_numpy_file(path: Path, min_len: int = 6) -> list[ExtractedSeries]:
    """Extract numeric sequences from .npy and .npz archives (safe allow_pickle=False)."""
    src = str(path)
    ext = path.suffix.lower()
    if ext == ".npy":
        arr = np.load(src, allow_pickle=False)
        return _array_to_series(arr, src, "npy", var_name=path.stem, min_len=min_len)
    if ext == ".npz":
        out: list[ExtractedSeries] = []
        with np.load(src, allow_pickle=False) as npz:
            for k in npz.files:
                out.extend(_array_to_series(npz[k], src, "npz", var_name=k, min_len=min_len))
        return out
    return []


def _clean_latex_cell(cell: str) -> str:
    s = cell.strip()
    s = s.replace("$", "")
    s = s.replace(r"\pm", "±").replace(r"\mp", "±")
    s = s.replace(r"\%", "%")
    for _ in range(3):
        next_s = _LATEX_CMD_WRAP_RE.sub(r"\1", s)
        if next_s == s:
            break
        s = next_s
    s = re.sub(r"\\[a-zA-Z]+\*?", "", s)
    return s.replace("{", "").replace("}", "").strip()


def extract_latex_file(path: Path, min_len: int = 6) -> list[ExtractedSeries]:
    """Extract tabular numeric columns and PGFPlots coordinate series from LaTeX (.tex) sources."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    # Strip LaTeX line comments (unescaped %)
    text = re.sub(r"(?<!\\)%[^\n]*", "", raw)
    src = str(path)
    out: list[ExtractedSeries] = []

    for t_idx, match in enumerate(_LATEX_TABULAR_RE.finditer(text)):
        body = match.group(2)
        raw_rows = body.split(r"\\")
        rows: list[list[str]] = []
        for rr in raw_rows:
            cleaned_row = re.sub(r"\\(?:hline|toprule|midrule|bottomrule|cline\{[^}]*\})", "", rr).strip()
            if not cleaned_row or "&" not in cleaned_row:
                continue
            cells = [_clean_latex_cell(c) for c in cleaned_row.split("&")]
            rows.append(cells)
        if rows:
            out.extend(rows_to_series(rows, src, "latex_table", table_label=f"tex_table{t_idx}", min_len=min_len))

    for p_idx, pmatch in enumerate(_PGFPLOTS_COORDS_RE.finditer(text)):
        pairs = _COORD_PAIR_RE.findall(pmatch.group(1))
        if len(pairs) >= min_len:
            xs = np.asarray([float(px) for px, _ in pairs], dtype=np.float64)
            ys = np.asarray([float(py) for _, py in pairs], dtype=np.float64)
            gkey = f"pgfplot_{p_idx}"
            loc_x = f"pgfplot={p_idx} (n={len(pairs)}) axis=x"
            loc_y = f"pgfplot={p_idx} (n={len(pairs)}) axis=y"
            out.append(
                ExtractedSeries(
                    series_id=f"{path.name}:pgf{p_idx}:x",
                    source_path=src,
                    format_type="latex_plot",
                    kind="scatter_x",
                    locator=loc_x,
                    values=xs,
                    paired_values=ys,
                    paired_locator=loc_y,
                    group_key=gkey,
                )
            )
            out.append(
                ExtractedSeries(
                    series_id=f"{path.name}:pgf{p_idx}:y",
                    source_path=src,
                    format_type="latex_plot",
                    kind="scatter_y",
                    locator=loc_y,
                    values=ys,
                    paired_values=xs,
                    paired_locator=loc_x,
                    group_key=gkey,
                )
            )
    return out
