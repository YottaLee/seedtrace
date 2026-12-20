"""Multi-format sequence extractors for tables, spreadsheets, archives, SVG, and PDF."""

from seedtrace.extractors.dispatcher import (
    extract_from_target,
    extract_from_targets,
    extract_single_file,
    is_supported_file,
)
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
    parse_numeric_cell,
    rows_to_series,
)

__all__ = [
    "extract_delimited_file",
    "extract_docx_tables",
    "extract_excel_file",
    "extract_from_target",
    "extract_from_targets",
    "extract_html_or_xml_tables",
    "extract_json_file",
    "extract_latex_file",
    "extract_markdown_tables",
    "extract_mat_file",
    "extract_numpy_file",
    "extract_pdf_file",
    "extract_r_data_file",
    "extract_raster_file",
    "extract_readstat_file",
    "extract_single_file",
    "extract_svg_file",
    "is_supported_file",
    "parse_numeric_cell",
    "rows_to_series",
]
