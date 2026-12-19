"""seedtrace: Forensic detection of seeded PRNG sequences in data and vector graphics."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from seedtrace.extractors import extract_from_target
from seedtrace.index import FingerprintIndex, build_fingerprint_index, resolve_index_dir
from seedtrace.match import SeriesScanner
from seedtrace.models import ExtractedSeries, StreamSpec, TargetScanResult, VerifiedHit
from seedtrace.replay import format_verification_table, generate_replay_script

__version__ = "0.1.0"


def scan_path(
    target: str | Path | Sequence[str | Path],
    index_dir: str | Path | None = None,
    min_net_bits: float = 10.0,
    auto_build_preset: str | None = "standard",
) -> TargetScanResult:
    """High-level convenience helper to extract and scan one or more files, archives, or folders."""
    resolved_idx = resolve_index_dir(index_dir)
    if not (resolved_idx / "manifest.json").is_file():
        if auto_build_preset is not None:
            build_fingerprint_index(index_dir=resolved_idx, preset=auto_build_preset)
        else:
            raise FileNotFoundError(
                f"No index found at {resolved_idx}. Build one with build_fingerprint_index() "
                "or pass auto_build_preset='quick'."
            )
    index = FingerprintIndex(resolved_idx)
    if isinstance(target, (str, Path)):
        targets = [target]
    else:
        targets = list(target)
    files_count = 0
    series_list: list[ExtractedSeries] = []
    resolved_paths: list[str] = []
    for item in targets:
        resolved_paths.append(str(Path(item).expanduser().resolve()))
        fc, sub_s = extract_from_target(item)
        files_count += fc
        series_list.extend(sub_s)
    label = resolved_paths[0] if len(resolved_paths) == 1 else f"{resolved_paths[0]} (+{len(resolved_paths) - 1} more)"
    scanner = SeriesScanner(index=index, min_net_bits=min_net_bits)
    return scanner.scan_collection(
        target_path=label,
        files_scanned=files_count,
        series_list=series_list,
    )


__all__ = [
    "__version__",
    "ExtractedSeries",
    "FingerprintIndex",
    "SeriesScanner",
    "StreamSpec",
    "TargetScanResult",
    "VerifiedHit",
    "build_fingerprint_index",
    "extract_from_target",
    "format_verification_table",
    "generate_replay_script",
    "resolve_index_dir",
    "scan_path",
]
