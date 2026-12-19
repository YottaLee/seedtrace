"""Unified file, directory, and archive dispatcher for series extraction."""

from __future__ import annotations

from pathlib import Path
import tarfile
import tempfile
import zipfile

from seedtrace.extractors.pdf_extract import extract_pdf_file
from seedtrace.extractors.raster_scatter import extract_raster_file
from seedtrace.extractors.stat_packages import (
    extract_latex_file,
    extract_mat_file,
    extract_numpy_file,
    extract_r_data_file,
    extract_readstat_file,
)
from seedtrace.extractors.svg_vector import extract_svg_file
from seedtrace.extractors.tabular import (
    extract_delimited_file,
    extract_docx_tables,
    extract_excel_file,
    extract_html_or_xml_tables,
    extract_json_file,
    extract_markdown_tables,
)
from seedtrace.models import ExtractedSeries

DELIMITED_EXTS = {".csv", ".tsv", ".txt", ".dat"}
EXCEL_EXTS = {".xlsx", ".xlsm"}
HTML_XML_EXTS = {".html", ".htm", ".xml", ".nxml"}
MARKDOWN_EXTS = {".md", ".markdown"}
READSTAT_EXTS = {".dta", ".sav", ".zsav", ".por", ".sas7bdat", ".xpt"}
RDATA_EXTS = {".rds", ".rda", ".rdata"}
NUMPY_EXTS = {".npy", ".npz"}
RASTER_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
ARCHIVE_EXTS = {".zip", ".tar", ".tgz"}

SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache"}


def is_supported_file(path: Path) -> bool:
    name_lower = path.name.lower()
    if name_lower.endswith(".tar.gz"):
        return True
    ext = path.suffix.lower()
    return ext in (
        DELIMITED_EXTS
        | EXCEL_EXTS
        | HTML_XML_EXTS
        | MARKDOWN_EXTS
        | READSTAT_EXTS
        | RDATA_EXTS
        | NUMPY_EXTS
        | RASTER_EXTS
        | ARCHIVE_EXTS
        | {".json", ".docx", ".svg", ".pdf", ".mat", ".tex"}
    )


def extract_single_file(path: Path, display_path: str | None = None) -> list[ExtractedSeries]:
    """Extract numeric sequences from a single supported non-archive file."""
    ext = path.suffix.lower()
    series: list[ExtractedSeries] = []
    try:
        if ext in DELIMITED_EXTS:
            series = extract_delimited_file(path)
        elif ext in EXCEL_EXTS:
            series = extract_excel_file(path)
        elif ext == ".json":
            series = extract_json_file(path)
        elif ext in HTML_XML_EXTS:
            series = extract_html_or_xml_tables(path)
        elif ext in MARKDOWN_EXTS:
            series = extract_markdown_tables(path)
        elif ext == ".docx":
            series = extract_docx_tables(path)
            series.extend(_extract_docx_embedded_media(path))
        elif ext in READSTAT_EXTS:
            series = extract_readstat_file(path)
        elif ext in RDATA_EXTS:
            series = extract_r_data_file(path)
        elif ext == ".mat":
            series = extract_mat_file(path)
        elif ext in NUMPY_EXTS:
            series = extract_numpy_file(path)
        elif ext == ".tex":
            series = extract_latex_file(path)
        elif ext in RASTER_EXTS:
            series = extract_raster_file(path)
        elif ext == ".svg":
            series = extract_svg_file(path)
        elif ext == ".pdf":
            series = extract_pdf_file(path)
    except Exception:
        return []

    if display_path is not None:
        for s in series:
            s.source_path = display_path
    return series


def _extract_docx_embedded_media(docx_path: Path) -> list[ExtractedSeries]:
    """Extract numeric series from raster/SVG figures embedded inside `word/media/` of a .docx."""
    if not zipfile.is_zipfile(docx_path):
        return []
    out: list[ExtractedSeries] = []
    with tempfile.TemporaryDirectory(prefix="seedtrace_docx_") as tmp_str:
        tmp_dir = Path(tmp_str)
        with zipfile.ZipFile(docx_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir() or not info.filename.startswith("word/media/"):
                    continue
                if info.file_size > 50 * 1024 * 1024:
                    continue
                media_name = Path(info.filename).name
                ext = Path(media_name).suffix.lower()
                if ext not in (RASTER_EXTS | {".svg"}):
                    continue
                dest = tmp_dir / media_name
                dest.write_bytes(zf.read(info))
                sub = extract_svg_file(dest) if ext == ".svg" else extract_raster_file(dest)
                for s in sub:
                    s.source_path = str(docx_path)
                    s.series_id = f"{docx_path.name}:{media_name}:{s.series_id.split(':', 1)[-1]}"
                    s.locator = f"media={media_name} {s.locator}"
                    out.append(s)
    return out


def _extract_archive(archive_path: Path, display_prefix: str) -> tuple[int, list[ExtractedSeries]]:
    """Safely unpack supported members from a .zip or .tar(.gz) archive and extract series."""
    files_count = 0
    collected: list[ExtractedSeries] = []

    with tempfile.TemporaryDirectory(prefix="seedtrace_arc_") as tmp_str:
        tmp_root = Path(tmp_str).resolve()
        name_lower = archive_path.name.lower()

        if name_lower.endswith(".zip"):
            with zipfile.ZipFile(archive_path, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir() or info.file_size > 100 * 1024 * 1024:
                        continue
                    rel_name = Path(info.filename).name
                    if not rel_name or rel_name.startswith("."):
                        continue
                    dest = (tmp_root / info.filename).resolve()
                    if not str(dest).startswith(str(tmp_root)):
                        continue
                    if not is_supported_file(dest) or dest.suffix.lower() in ARCHIVE_EXTS:
                        continue
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(zf.read(info))
                    files_count += 1
                    collected.extend(
                        extract_single_file(dest, display_path=f"{display_prefix}!/{info.filename}")
                    )
        elif name_lower.endswith((".tar", ".tar.gz", ".tgz")):
            with tarfile.open(archive_path, "r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile() or member.size > 100 * 1024 * 1024:
                        continue
                    dest = (tmp_root / member.name).resolve()
                    if not str(dest).startswith(str(tmp_root)):
                        continue
                    if not is_supported_file(dest) or dest.suffix.lower() in ARCHIVE_EXTS:
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(fobj.read())
                    files_count += 1
                    collected.extend(
                        extract_single_file(dest, display_path=f"{display_prefix}!/{member.name}")
                    )

    return files_count, collected


def extract_from_target(target: str | Path) -> tuple[int, list[ExtractedSeries]]:
    """Extract all candidate numeric sequences from a file, archive, or directory tree.

    Returns `(files_scanned, extracted_series_list)`.
    """
    root = Path(target).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Target path does not exist: {root}")

    if root.is_file():
        name_lower = root.name.lower()
        if name_lower.endswith(".tar.gz") or root.suffix.lower() in ARCHIVE_EXTS:
            return _extract_archive(root, str(root))
        return 1, extract_single_file(root)

    files_scanned = 0
    all_series: list[ExtractedSeries] = []
    for item in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in item.parts):
            continue
        if not item.is_file() or item.name.startswith("."):
            continue
        if not is_supported_file(item):
            continue

        name_lower = item.name.lower()
        if name_lower.endswith(".tar.gz") or item.suffix.lower() in ARCHIVE_EXTS:
            sub_cnt, sub_series = _extract_archive(item, str(item))
            files_scanned += sub_cnt
            all_series.extend(sub_series)
        else:
            files_scanned += 1
            all_series.extend(extract_single_file(item))

    return files_scanned, all_series
