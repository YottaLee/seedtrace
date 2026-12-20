"""4-point affine-invariant ratio fingerprinting and entry bit-packing."""

from __future__ import annotations

import numpy as np

QUANT_BITS = 12
QUANT_BINS = 1 << QUANT_BITS          # 4096 bins per ratio axis
NUM_BUCKETS = 1 << (2 * QUANT_BITS)   # 16,777,216 CSR hash buckets

OFFSET_BITS = 14
MAX_STREAM_LENGTH = 1 << OFFSET_BITS  # 16,384 draws max per indexed row
OFFSET_MASK = MAX_STREAM_LENGTH - 1
MAX_INDEX_ROWS = 1 << (32 - OFFSET_BITS)  # 262,144 stream rows max

DEFAULT_DENOM_RATIO = 0.15
_INV_PI = 1.0 / np.pi


def compute_window_fingerprints(
    values: np.ndarray,
    denom_ratio: float = DEFAULT_DENOM_RATIO,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute scale-, shift-, and sign-invariant 4-point keys for a 1D float array.

    For each 4-tuple (v0, v1, v2, v3) where |v1 - v0| >= denom_ratio * (max - min),
    computes r1 = (v2 - v0)/(v1 - v0) and r2 = (v3 - v0)/(v1 - v0), maps each ratio
    through arctan(r)/pi + 0.5 into [0, QUANT_BINS - 1], and packs (q1, q2) into a
    24-bit uint32 bucket key.

    Returns:
        offsets: int32 array of valid starting indices
        q1: int32 array of first quantized ratio coordinates
        q2: int32 array of second quantized ratio coordinates
        keys: uint32 array of packed 24-bit bucket keys
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] < 4:
        empty_i32 = np.empty(0, dtype=np.int32)
        return empty_i32, empty_i32, empty_i32, np.empty(0, dtype=np.uint32)

    v0 = arr[:-3]
    v1 = arr[1:-2]
    v2 = arr[2:-1]
    v3 = arr[3:]

    w_max = np.maximum(np.maximum(v0, v1), np.maximum(v2, v3))
    w_min = np.minimum(np.minimum(v0, v1), np.minimum(v2, v3))
    spread = w_max - w_min
    d1 = v1 - v0

    valid = np.isfinite(spread) & (spread > 1e-12) & (np.abs(d1) >= denom_ratio * spread)
    offsets = np.flatnonzero(valid).astype(np.int32)
    if offsets.shape[0] == 0:
        empty_i32 = np.empty(0, dtype=np.int32)
        return empty_i32, empty_i32, empty_i32, np.empty(0, dtype=np.uint32)

    inv_d1 = 1.0 / d1[valid]
    r1 = (v2[valid] - v0[valid]) * inv_d1
    r2 = (v3[valid] - v0[valid]) * inv_d1

    u1 = np.arctan(r1) * _INV_PI + 0.5
    u2 = np.arctan(r2) * _INV_PI + 0.5

    q1 = np.clip(np.floor(u1 * QUANT_BINS).astype(np.int32), 0, QUANT_BINS - 1)
    q2 = np.clip(np.floor(u2 * QUANT_BINS).astype(np.int32), 0, QUANT_BINS - 1)
    keys = (q1.astype(np.uint32) << QUANT_BITS) | q2.astype(np.uint32)
    return offsets, q1, q2, keys


def compute_window_fingerprints_2d(
    values_2d: np.ndarray,
    row_indices: np.ndarray,
    denom_ratio: float = DEFAULT_DENOM_RATIO,
    chunk_rows: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 2D `(num_rows, length)` batch extractor returning `(keys_u32, entries_u32)`."""
    if values_2d.ndim != 2 or values_2d.shape[0] == 0 or values_2d.shape[1] < 4:
        return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint32)

    n_rows = int(values_2d.shape[0])
    w_len = int(values_2d.shape[1]) - 3
    row_u32 = np.asarray(row_indices, dtype=np.uint32)
    off_u32 = (np.arange(w_len, dtype=np.uint32) & np.uint32(OFFSET_MASK))[None, :]
    key_parts: list[np.ndarray] = []
    ent_parts: list[np.ndarray] = []

    for r0 in range(0, n_rows, chunk_rows):
        r1_idx = min(n_rows, r0 + chunk_rows)
        arr = np.ascontiguousarray(values_2d[r0:r1_idx], dtype=np.float64)
        r_ids = row_u32[r0:r1_idx]

        v0 = arr[:, :-3]
        v1 = arr[:, 1:-2]
        v2 = arr[:, 2:-1]
        v3 = arr[:, 3:]

        w_max = np.maximum(np.maximum(v0, v1), np.maximum(v2, v3))
        w_min = np.minimum(np.minimum(v0, v1), np.minimum(v2, v3))
        spread = w_max - w_min
        d1 = v1 - v0

        valid = np.isfinite(spread) & (spread > 1e-12) & (np.abs(d1) >= denom_ratio * spread)
        if not np.any(valid):
            continue

        safe_d1 = np.where(valid, d1, 1.0)
        inv_d1 = 1.0 / safe_d1
        u1 = (np.arctan((v2 - v0) * inv_d1) * _INV_PI + 0.5) * QUANT_BINS
        u2 = (np.arctan((v3 - v0) * inv_d1) * _INV_PI + 0.5) * QUANT_BINS

        q1 = np.clip(np.floor(u1).astype(np.int32), 0, QUANT_BINS - 1).astype(np.uint32)
        q2 = np.clip(np.floor(u2).astype(np.int32), 0, QUANT_BINS - 1).astype(np.uint32)
        keys_blk = (q1 << np.uint32(QUANT_BITS)) | q2
        ents_blk = (r_ids[:, None] << np.uint32(OFFSET_BITS)) | off_u32
        key_parts.append(keys_blk[valid])
        ent_parts.append(ents_blk[valid])

    if not key_parts:
        return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint32)
    if len(key_parts) == 1:
        return key_parts[0], ent_parts[0]
    return np.concatenate(key_parts), np.concatenate(ent_parts)


def expand_neighborhood_keys(
    obs_offsets: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
    radius: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand quantized (q1, q2) points into a (2*radius+1)^2 L_inf neighborhood."""
    if obs_offsets.shape[0] == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.uint32)
    if radius <= 0:
        keys = (q1.astype(np.uint32) << QUANT_BITS) | q2.astype(np.uint32)
        return obs_offsets, keys

    deltas = np.arange(-radius, radius + 1, dtype=np.int32)
    dq1, dq2 = np.meshgrid(deltas, deltas, indexing="ij")
    dq1_flat = dq1.ravel()[:, None]
    dq2_flat = dq2.ravel()[:, None]

    nq1 = q1[None, :] + dq1_flat
    nq2 = q2[None, :] + dq2_flat
    obs_grid = np.broadcast_to(obs_offsets[None, :], nq1.shape)

    in_bounds = (nq1 >= 0) & (nq1 < QUANT_BINS) & (nq2 >= 0) & (nq2 < QUANT_BINS)
    valid_q1 = nq1[in_bounds].astype(np.uint32)
    valid_q2 = nq2[in_bounds].astype(np.uint32)
    valid_obs = obs_grid[in_bounds].astype(np.int32)
    valid_keys = (valid_q1 << QUANT_BITS) | valid_q2
    return valid_obs, valid_keys


def pack_entries(row_indices: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Pack (row_idx, stream_offset) into uint32: upper 18 bits row, lower 14 bits offset."""
    return (row_indices.astype(np.uint32) << OFFSET_BITS) | (
        offsets.astype(np.uint32) & OFFSET_MASK
    )


def unpack_entries(entries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack uint32 entries into (row_indices, stream_offsets) int32 arrays."""
    rows = (entries >> OFFSET_BITS).astype(np.int32)
    offs = (entries & OFFSET_MASK).astype(np.int32)
    return rows, offs
