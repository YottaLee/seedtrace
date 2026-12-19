"""Fingerprint computation and memory-mapped CSR index storage."""

from seedtrace.index.fingerprint import compute_window_fingerprints
from seedtrace.index.store import (
    PRESET_CONFIGS,
    FingerprintIndex,
    build_fingerprint_index,
    resolve_index_dir,
)

__all__ = [
    "PRESET_CONFIGS",
    "FingerprintIndex",
    "build_fingerprint_index",
    "compute_window_fingerprints",
    "resolve_index_dir",
]
