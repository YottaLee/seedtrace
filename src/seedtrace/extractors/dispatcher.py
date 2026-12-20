"""Unified file, directory, and archive dispatcher for series extraction."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import tarfile
import tempfile
from typing import Callable, Sequence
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


def _resolve_worker_count(workers: int | None) -> int:
    if workers is None:
        return 1
    if workers <= 0:
        return max(1, os.cpu_count() or 1)
    return max(1, int(workers))


def _extract_work_item(task: tuple[int, str, str | None]) -> tuple[int, list[ExtractedSeries]]:
    idx, file_str, disp = task
    return idx, extract_single_file(Path(file_str), display_path=disp)


def _stage_archive_items(
    archive_path: Path,
    display_prefix: str,
    stage_dir: Path,
) -> list[tuple[Path, str]]:
    """Unpack supported non-archive members into `stage_dir` for sequential or parallel extraction."""
    staged: list[tuple[Path, str]] = []
    stage_root = stage_dir.resolve()
    name_lower = archive_path.name.lower()

    if name_lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir() or info.file_size > 100 * 1024 * 1024:
                    continue
                rel_name = Path(info.filename).name
                if not rel_name or rel_name.startswith("."):
                    continue
                dest = (stage_root / info.filename).resolve()
                if not str(dest).startswith(str(stage_root)):
                    continue
                if not is_supported_file(dest) or dest.suffix.lower() in ARCHIVE_EXTS:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(info))
                staged.append((dest, f"{display_prefix}!/{info.filename}"))
    elif name_lower.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile() or member.size > 100 * 1024 * 1024:
                    continue
                dest = (stage_root / member.name).resolve()
                if not str(dest).startswith(str(stage_root)):
                    continue
                if not is_supported_file(dest) or dest.suffix.lower() in ARCHIVE_EXTS:
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(fobj.read())
                staged.append((dest, f"{display_prefix}!/{member.name}"))

    return staged


def extract_from_targets(
    targets: Sequence[str | Path],
    workers: int = 1,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[int, list[ExtractedSeries]]:
    """Extract numeric sequences across multiple files, archives, or directories (optionally in parallel)."""
    roots: list[Path] = []
    for raw_t in targets:
        rp = Path(raw_t).expanduser().resolve()
        if not rp.exists():
            raise FileNotFoundError(f"Target path does not exist: {rp}")
        roots.append(rp)

    eff_workers = _resolve_worker_count(workers)
    with tempfile.TemporaryDirectory(prefix="seedtrace_arc_") as tmp_str:
        tmp_base = Path(tmp_str).resolve()
        work_items: list[tuple[Path, str | None]] = []
        arc_seq = 0

        for root in roots:
            if root.is_file():
                name_lower = root.name.lower()
                if name_lower.endswith(".tar.gz") or root.suffix.lower() in ARCHIVE_EXTS:
                    sub_dir = tmp_base / f"a{arc_seq}"
                    arc_seq += 1
                    sub_dir.mkdir(parents=True, exist_ok=True)
                    for dest, disp in _stage_archive_items(root, str(root), sub_dir):
                        work_items.append((dest, disp))
                else:
                    work_items.append((root, None))
            else:
                for item in sorted(root.rglob("*")):
                    if any(part in SKIP_DIRS for part in item.parts):
                        continue
                    if not item.is_file() or item.name.startswith("."):
                        continue
                    if not is_supported_file(item):
                        continue
                    name_lower = item.name.lower()
                    if name_lower.endswith(".tar.gz") or item.suffix.lower() in ARCHIVE_EXTS:
                        sub_dir = tmp_base / f"a{arc_seq}"
                        arc_seq += 1
                        sub_dir.mkdir(parents=True, exist_ok=True)
                        for dest, disp in _stage_archive_items(item, str(item), sub_dir):
                            work_items.append((dest, disp))
                    else:
                        work_items.append((item, None))

        files_scanned = len(work_items)
        if files_scanned == 0:
            return 0, []

        if eff_workers <= 1 or files_scanned <= 1:
            all_series: list[ExtractedSeries] = []
            for idx, (fp, disp) in enumerate(work_items, 1):
                if progress_callback is not None:
                    label = Path(disp).name if disp else fp.name
                    progress_callback(idx, files_scanned, label)
                all_series.extend(extract_single_file(fp, display_path=disp))
            return files_scanned, all_series

        ordered_batches: list[list[ExtractedSeries]] = [[] for _ in range(files_scanned)]
        tasks = [(i, str(fp), disp) for i, (fp, disp) in enumerate(work_items)]
        done_cnt = 0
        with ProcessPoolExecutor(max_workers=min(eff_workers, files_scanned)) as pool:
            fut_map = {pool.submit(_extract_work_item, t): t for t in tasks}
            for fut in as_completed(fut_map):
                i_done, s_batch = fut.result()
                ordered_batches[i_done] = s_batch
                done_cnt += 1
                if progress_callback is not None:
                    _, fp_s, disp_s = fut_map[fut]
                    label = Path(disp_s).name if disp_s else Path(fp_s).name
                    progress_callback(done_cnt, files_scanned, label)

        merged: list[ExtractedSeries] = []
        for b in ordered_batches:
            merged.extend(b)
        return files_scanned, merged


def extract_from_target(
    target: str | Path,
    workers: int = 1,
) -> tuple[int, list[ExtractedSeries]]:
    """Extract all candidate numeric sequences from a file, archive, or directory tree.

    Returns `(files_scanned, extracted_series_list)`.
    """
    return extract_from_targets([target], workers=workers)
