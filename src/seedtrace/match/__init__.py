"""Statistical scoring and multi-pass PRNG sequence matching."""

from seedtrace.match.scanner import SeriesScanner
from seedtrace.match.stats import (
    beta_tail_bits,
    classify_confidence_tier,
    evaluate_affine_fit,
    infer_decimal_places,
    inspect_sequence_quality,
)

__all__ = [
    "SeriesScanner",
    "beta_tail_bits",
    "classify_confidence_tier",
    "evaluate_affine_fit",
    "infer_decimal_places",
    "inspect_sequence_quality",
]
