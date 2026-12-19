"""Core data models for seedtrace extraction, indexing, and forensic matching."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any
import numpy as np


@dataclass(frozen=True, slots=True)
class StreamSpec:
    """Identifies a specific PRNG engine, distribution, and draw stride."""

    engine: str
    distribution: str
    stride_mode: str = "contiguous"  # "contiguous" | "even" | "odd"

    @property
    def stream_id(self) -> str:
        return f"{self.engine}:{self.distribution}:{self.stride_mode}"

    @property
    def raw_stride(self) -> int:
        return 1 if self.stride_mode == "contiguous" else 2

    @property
    def raw_phase(self) -> int:
        return 1 if self.stride_mode == "odd" else 0

    @classmethod
    def from_id(cls, stream_id: str) -> StreamSpec:
        parts = stream_id.split(":")
        if len(parts) == 2:
            return cls(engine=parts[0], distribution=parts[1], stride_mode="contiguous")
        if len(parts) == 3:
            return cls(engine=parts[0], distribution=parts[1], stride_mode=parts[2])
        raise ValueError(f"Invalid stream_id format: {stream_id!r}")


@dataclass(slots=True)
class ExtractedSeries:
    """A 1D numeric sequence extracted from a table, spreadsheet, or vector graphic."""

    series_id: str
    source_path: str
    format_type: str
    kind: str
    locator: str
    values: np.ndarray
    paired_values: np.ndarray | None = None
    paired_locator: str | None = None
    decimal_places: int | None = None
    group_key: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return int(self.values.shape[0])


@dataclass(slots=True)
class VerifiedHit:
    """A statistically significant match between an observed series and a seeded PRNG stream."""

    series_id: str
    source_path: str
    format_type: str
    locator: str
    stream_id: str
    engine: str
    distribution: str
    stride_mode: str
    seed: int
    match_mode: str
    stream_offset: int
    raw_draw_offset: int
    raw_draw_stride: int
    obs_start: int
    obs_count: int
    intercept: float
    scale: float
    pearson_r: float
    rel_rmse: float
    max_abs_err: float
    raw_bits: float
    penalty_bits: float
    net_bits: float
    fwer_bound: float
    confidence_tier: str
    trend_slope: float | None = None
    paired_locator: str | None = None
    paired_2d_partner: str | None = None
    observed_sample: list[float] = field(default_factory=list)
    reconstructed_sample: list[float] = field(default_factory=list)
    raw_draw_sample: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerifiedHit:
        return cls(**data)


@dataclass(slots=True)
class TargetScanResult:
    """Aggregated scan outcome for a file, archive, or directory tree."""

    target_path: str
    files_scanned: int
    series_extracted: int
    series_tested: int
    threshold_bits: float
    elapsed_sec: float
    hits: list[VerifiedHit] = field(default_factory=list)
    subthreshold_hits: list[VerifiedHit] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_path": self.target_path,
            "files_scanned": self.files_scanned,
            "series_extracted": self.series_extracted,
            "series_tested": self.series_tested,
            "threshold_bits": self.threshold_bits,
            "elapsed_sec": round(self.elapsed_sec, 4),
            "hits": [h.to_dict() for h in self.hits],
            "subthreshold_hits": [h.to_dict() for h in self.subthreshold_hits],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TargetScanResult:
        return cls(
            target_path=data["target_path"],
            files_scanned=int(data["files_scanned"]),
            series_extracted=int(data["series_extracted"]),
            series_tested=int(data["series_tested"]),
            threshold_bits=float(data["threshold_bits"]),
            elapsed_sec=float(data["elapsed_sec"]),
            hits=[VerifiedHit.from_dict(item) for item in data.get("hits", [])],
            subthreshold_hits=[
                VerifiedHit.from_dict(item) for item in data.get("subthreshold_hits", [])
            ],
        )
