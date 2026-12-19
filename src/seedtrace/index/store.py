"""Memory-mapped CSR fingerprint index builder and O(1) lookup store."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

from seedtrace.index.fingerprint import (
    MAX_INDEX_ROWS,
    MAX_STREAM_LENGTH,
    NUM_BUCKETS,
    QUANT_BINS,
    QUANT_BITS,
    compute_window_fingerprints,
    expand_neighborhood_keys,
    pack_entries,
    unpack_entries,
)
from seedtrace.models import StreamSpec
from seedtrace.streams.catalog import build_seed_list, default_stream_specs
from seedtrace.streams.engines import generate_raw_draws

PRESET_CONFIGS: dict[str, dict[str, Any]] = {
    "quick": {
        "max_dense_seed": 199,
        "include_landmarks": True,
        "stream_length": 1024,
        "engines": None,
        "include_interleaved": True,
    },
    "standard": {
        "max_dense_seed": 1999,
        "include_landmarks": True,
        "stream_length": 4096,
        "engines": None,
        "include_interleaved": True,
    },
    "full": {
        "max_dense_seed": 4999,
        "include_landmarks": True,
        "stream_length": 4096,
        "engines": None,
        "include_interleaved": True,
    },
}


def resolve_index_dir(index_dir: str | Path | None = None) -> Path:
    if index_dir is not None:
        return Path(index_dir).expanduser().resolve()
    env_dir = os.environ.get("SEEDTRACE_INDEX_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / ".cache" / "seedtrace" / "index").resolve()


def build_fingerprint_index(
    index_dir: str | Path | None = None,
    preset: str = "standard",
    max_dense_seed: int | None = None,
    extra_seeds: list[int] | None = None,
    stream_length: int | None = None,
    engines: list[str] | None = None,
    include_interleaved: bool | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> Path:
    """Build and persist a memory-mappable CSR PRNG fingerprint index."""
    if preset not in PRESET_CONFIGS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {tuple(PRESET_CONFIGS)}")
    cfg = dict(PRESET_CONFIGS[preset])

    dense_max = cfg["max_dense_seed"] if max_dense_seed is None else max_dense_seed
    length = cfg["stream_length"] if stream_length is None else stream_length
    eng_list = cfg["engines"] if engines is None else engines
    interleave = cfg["include_interleaved"] if include_interleaved is None else include_interleaved

    if not (16 <= length <= MAX_STREAM_LENGTH):
        raise ValueError(f"stream_length must be in [16, {MAX_STREAM_LENGTH}], got {length}")

    seeds = build_seed_list(
        max_dense_seed=dense_max,
        include_landmarks=cfg["include_landmarks"],
        extra_seeds=extra_seeds,
    )
    specs = default_stream_specs(engines=eng_list, include_interleaved=interleave)

    num_specs = len(specs)
    num_seeds = len(seeds)
    num_rows = num_specs * num_seeds
    if num_rows == 0:
        raise ValueError("Index configuration produced zero stream rows.")
    if num_rows > MAX_INDEX_ROWS:
        raise ValueError(
            f"Total stream rows ({num_rows}) exceeds limit ({MAX_INDEX_ROWS}). "
            "Reduce seed count or engines."
        )

    out_dir = resolve_index_dir(index_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    streams_path = out_dir / "streams.f32.npy"
    streams_mm = np.lib.format.open_memmap(
        streams_path,
        mode="w+",
        dtype=np.float32,
        shape=(num_rows, length),
    )

    # Group specs by (engine, distribution) so contiguous/even/odd share a single raw draw generation
    spec_groups: dict[tuple[str, str], list[tuple[int, StreamSpec]]] = defaultdict(list)
    for spec_idx, spec in enumerate(specs):
        spec_groups[(spec.engine, spec.distribution)].append((spec_idx, spec))

    key_chunks: list[np.ndarray] = [np.empty(0, dtype=np.uint32)] * num_rows
    entry_chunks: list[np.ndarray] = [np.empty(0, dtype=np.uint32)] * num_rows

    total_groups = len(spec_groups)
    for g_idx, ((eng, dist), member_specs) in enumerate(spec_groups.items(), 1):
        if progress_callback is not None:
            progress_callback(g_idx, total_groups, f"{eng}:{dist}")
        need_double = any(sp.stride_mode != "contiguous" for _, sp in member_specs)
        raw_len = 2 * length if need_double else length

        for seed_idx, seed in enumerate(seeds):
            raw_vals = generate_raw_draws(eng, dist, seed, raw_len)
            for spec_idx, spec in member_specs:
                if spec.stride_mode == "contiguous":
                    vals = raw_vals[:length]
                elif spec.stride_mode == "even":
                    vals = np.ascontiguousarray(raw_vals[0::2])
                else:
                    vals = np.ascontiguousarray(raw_vals[1::2])

                r_idx = spec_idx * num_seeds + seed_idx
                streams_mm[r_idx, :] = vals.astype(np.float32)
                offs, _, _, keys = compute_window_fingerprints(vals)
                if offs.shape[0] > 0:
                    rows_arr = np.full(offs.shape[0], r_idx, dtype=np.int32)
                    key_chunks[r_idx] = keys
                    entry_chunks[r_idx] = pack_entries(rows_arr, offs)

    streams_mm.flush()
    del streams_mm

    if key_chunks:
        all_keys = np.concatenate(key_chunks)
        all_entries = np.concatenate(entry_chunks)
    else:
        all_keys = np.empty(0, dtype=np.uint32)
        all_entries = np.empty(0, dtype=np.uint32)
    del key_chunks, entry_chunks

    order = np.argsort(all_keys, kind="quicksort")
    sorted_keys = all_keys[order]
    sorted_entries = all_entries[order]
    del all_keys, all_entries, order

    counts = np.bincount(sorted_keys.astype(np.int64), minlength=NUM_BUCKETS)
    del sorted_keys

    bucket_offsets = np.empty(NUM_BUCKETS + 1, dtype=np.uint32)
    bucket_offsets[0] = 0
    np.cumsum(counts, dtype=np.uint64, out=None)
    bucket_offsets[1:] = np.cumsum(counts, dtype=np.uint32)

    np.save(out_dir / "bucket_offsets.u32.npy", bucket_offsets)
    np.save(out_dir / "entries.u32.npy", sorted_entries)

    manifest = {
        "format_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "preset": preset,
        "quant_bits": QUANT_BITS,
        "stream_length": length,
        "num_rows": num_rows,
        "num_entries": int(sorted_entries.shape[0]),
        "specs": [s.stream_id for s in specs],
        "seeds": seeds,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_dir


class FingerprintIndex:
    """Read-only memory-mapped CSR fingerprint index for sub-millisecond candidate lookup."""

    def __init__(self, index_dir: str | Path | None = None) -> None:
        self.index_dir = resolve_index_dir(index_dir)
        manifest_path = self.index_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"No seedtrace index found at {self.index_dir}. "
                "Run `seedtrace index` first to build one."
            )
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.specs: list[StreamSpec] = [StreamSpec.from_id(s) for s in self.manifest["specs"]]
        self.seeds: list[int] = [int(s) for s in self.manifest["seeds"]]
        self.num_specs: int = len(self.specs)
        self.num_seeds: int = len(self.seeds)
        self.num_rows: int = int(self.manifest["num_rows"])
        self.stream_length: int = int(self.manifest["stream_length"])
        self.num_entries: int = int(self.manifest["num_entries"])

        self.streams: np.ndarray = np.load(self.index_dir / "streams.f32.npy", mmap_mode="r")
        self.bucket_offsets: np.ndarray = np.load(
            self.index_dir / "bucket_offsets.u32.npy", mmap_mode="r"
        )
        self.entries: np.ndarray = np.load(self.index_dir / "entries.u32.npy", mmap_mode="r")
        self._prefix_cache: np.ndarray | None = None
        self._diff2_index: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def get_prefix_block(self, cols: int = 128) -> np.ndarray:
        """Return a C-contiguous in-RAM float32 copy of the first `cols` stream draws for fast BLAS/sort."""
        w = min(cols, self.stream_length)
        if self._prefix_cache is None or self._prefix_cache.shape[1] < w:
            cap = min(max(w, 128), self.stream_length)
            self._prefix_cache = np.ascontiguousarray(self.streams[:, :cap], dtype=np.float32)
        return self._prefix_cache[:, :w]

    @property
    def search_space_windows(self) -> float:
        return float(max(1, self.num_rows * max(1, self.stream_length - 4)))

    def row_to_spec_seed(self, row_idx: int) -> tuple[StreamSpec, int]:
        spec_idx, seed_idx = divmod(int(row_idx), self.num_seeds)
        return self.specs[spec_idx], self.seeds[seed_idx]

    def query_diagonal_candidates(
        self,
        values: np.ndarray,
        radius: int = 1,
        max_candidates: int = 96,
        max_bucket_fanout: int = 2048,
        max_windows: int | None = None,
    ) -> list[tuple[int, int, int, int]]:
        """Lookup 4-point fingerprints and aggregate diagonal votes (row, stream_off - obs_off).

        Returns a list of `(row_idx, anchor_stream_offset, anchor_obs_offset, vote_count)`
        sorted by descending vote count.
        """
        obs_offs, q1, q2, _ = compute_window_fingerprints(values)
        if obs_offs.shape[0] == 0:
            return []
        if max_windows is not None and obs_offs.shape[0] > max_windows:
            sel = np.linspace(0, obs_offs.shape[0] - 1, max_windows, dtype=np.int32)
            obs_offs = obs_offs[sel]
            q1 = q1[sel]
            q2 = q2[sel]

        if radius <= 0:
            exp_obs, probe_keys = expand_neighborhood_keys(obs_offs, q1, q2, radius=0)
            if probe_keys.shape[0] == 0:
                return []
            starts = self.bucket_offsets[probe_keys].astype(np.int64)
            ends = self.bucket_offsets[probe_keys + 1].astype(np.int64)
            max_fanout = max_bucket_fanout
        else:
            # Contiguous horizontal CSR strip-slicing along q2: (2*radius+1) slices instead of (2*radius+1)^2
            deltas = np.arange(-radius, radius + 1, dtype=np.int32)[:, None]
            nq1 = q1[None, :] + deltas
            q2_lo_grid = np.broadcast_to(
                np.clip(q2[None, :] - radius, 0, QUANT_BINS - 1), nq1.shape
            )
            q2_hi_grid = np.broadcast_to(
                np.clip(q2[None, :] + radius, 0, QUANT_BINS - 1), nq1.shape
            )
            obs_grid = np.broadcast_to(obs_offs[None, :], nq1.shape)

            in_bounds = (nq1 >= 0) & (nq1 < QUANT_BINS)
            if not np.any(in_bounds):
                return []
            vq1 = nq1[in_bounds].astype(np.uint32)
            vlo = q2_lo_grid[in_bounds].astype(np.uint32)
            vhi = q2_hi_grid[in_bounds].astype(np.uint32)
            exp_obs = obs_grid[in_bounds].astype(np.int32)

            k_start = (vq1 << QUANT_BITS) | vlo
            k_end = ((vq1 << QUANT_BITS) | vhi) + 1
            starts = self.bucket_offsets[k_start].astype(np.int64)
            ends = self.bucket_offsets[k_end].astype(np.int64)
            max_fanout = max_bucket_fanout * (2 * radius + 1)

        counts = ends - starts

        valid = (counts > 0) & (counts <= max_fanout)
        if not np.any(valid):
            return []

        starts_v = starts[valid]
        counts_v = counts[valid]
        obs_v = exp_obs[valid]
        total = int(counts_v.sum())
        if total == 0 or total > 8_000_000:
            return []

        # Vectorized CSR variable-slice gather
        cum = np.cumsum(counts_v)
        group_starts = cum - counts_v
        flat_offsets = np.arange(total, dtype=np.int64) - np.repeat(group_starts, counts_v)
        entry_idx = np.repeat(starts_v, counts_v) + flat_offsets

        hit_entries = self.entries[entry_idx]
        hit_obs = np.repeat(obs_v.astype(np.int64), counts_v)
        hit_rows, hit_stream_offs = unpack_entries(hit_entries)

        rows64 = hit_rows.astype(np.int64)
        soffs64 = hit_stream_offs.astype(np.int64)
        # Diagonal key: stream_offset - obs_offset stays constant across an aligned block
        diag_bias = soffs64 - hit_obs + 65536
        vote_keys = (rows64 << 20) | (diag_bias & 0xFFFFF)

        if radius >= 3 and total > 200_000:
            order = np.argsort(vote_keys, kind="quicksort")
            sk = vote_keys[order]
            change = np.empty(total, dtype=bool)
            change[0] = True
            change[1:] = sk[1:] != sk[:-1]
            ustarts = np.flatnonzero(change)
            all_counts = np.empty(ustarts.shape[0], dtype=np.int64)
            all_counts[:-1] = ustarts[1:] - ustarts[:-1]
            all_counts[-1] = total - ustarts[-1]
            keep = np.flatnonzero(all_counts >= 2)
            if keep.shape[0] == 0:
                return []
            first_idx = order[ustarts[keep]]
            vote_counts = all_counts[keep]
        else:
            _, first_idx, vote_counts = np.unique(
                vote_keys, return_index=True, return_counts=True
            )
        # Prioritize multi-vote diagonals, then earlier stream offsets (offset 0 is most common)
        anchor_soffs = soffs64[first_idx]
        rank_order = np.argsort(-vote_counts * 100000 + anchor_soffs)
        top_order = rank_order[:max_candidates]

        results: list[tuple[int, int, int, int]] = []
        for idx in top_order:
            fi = int(first_idx[idx])
            results.append(
                (
                    int(rows64[fi]),
                    int(soffs64[fi]),
                    int(hit_obs[fi]),
                    int(vote_counts[idx]),
                )
            )
        return results

    def _ensure_diff2_index(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Lazy-build or mmap a stride-16 18-bit second-difference sign-code CSR index."""
        if self._diff2_index is not None:
            return self._diff2_index
        k_bits = 18
        if self.stream_length < k_bits + 6:
            return None

        contig_rows = np.asarray(
            [
                r
                for r in range(self.num_rows)
                if self.specs[r // self.num_seeds].stride_mode == "contiguous"
            ],
            dtype=np.int32,
        )
        if contig_rows.shape[0] == 0:
            return None

        p_offs = self.index_dir / "diff2_offsets.u32.npy"
        p_ents = self.index_dir / "diff2_entries.u32.npy"
        p_rows = self.index_dir / "diff2_rows.i32.npy"
        if p_offs.is_file() and p_ents.is_file() and p_rows.is_file():
            try:
                saved_rows = np.load(p_rows)
                if (
                    saved_rows.shape == contig_rows.shape
                    and int(saved_rows[-1]) == int(contig_rows[-1])
                ):
                    self._diff2_index = (
                        saved_rows,
                        np.load(p_offs, mmap_mode="r"),
                        np.load(p_ents, mmap_mode="r"),
                    )
                    return self._diff2_index
            except Exception:
                pass

        anchors = np.arange(0, self.stream_length - k_bits - 2, 16, dtype=np.int32)
        if anchors.shape[0] == 0 or anchors.shape[0] >= 1024:
            return None

        s_contig = np.asarray(self.streams[contig_rows], dtype=np.float32)
        codes = np.zeros((contig_rows.shape[0], anchors.shape[0]), dtype=np.uint32)
        for b in range(k_bits):
            d2_b = (
                s_contig[:, anchors + b]
                - 2.0 * s_contig[:, anchors + b + 1]
                + s_contig[:, anchors + b + 2]
            )
            codes |= (d2_b > 0.0).astype(np.uint32) << b

        flat_codes = codes.ravel()
        row_pos = np.repeat(
            np.arange(contig_rows.shape[0], dtype=np.uint32), anchors.shape[0]
        )
        anc_pos = np.tile(
            np.arange(anchors.shape[0], dtype=np.uint32), contig_rows.shape[0]
        )
        packed_val = (row_pos << 10) | anc_pos
        order = np.argsort(flat_codes, kind="quicksort")
        sorted_codes = flat_codes[order]
        packed_sorted = packed_val[order]
        counts = np.bincount(sorted_codes, minlength=1 << k_bits)
        offsets = np.zeros((1 << k_bits) + 1, dtype=np.uint32)
        offsets[1:] = np.cumsum(counts, dtype=np.uint32)

        try:
            np.save(p_rows, contig_rows)
            np.save(p_offs, offsets)
            np.save(p_ents, packed_sorted)
            self._diff2_index = (
                contig_rows,
                np.load(p_offs, mmap_mode="r"),
                np.load(p_ents, mmap_mode="r"),
            )
        except OSError:
            self._diff2_index = (contig_rows, offsets, packed_sorted)
        return self._diff2_index

    def query_diff2_sign_candidates(
        self,
        d2y: np.ndarray,
        max_candidates: int = 20,
    ) -> list[tuple[int, int, int, int]]:
        """Query 18-bit second-difference sign codes against stride-16 stream anchors in O(1)."""
        k_bits = 18
        m = int(d2y.shape[0])
        if m < k_bits + 4:
            return []
        idx_tuple = self._ensure_diff2_index()
        if idx_tuple is None:
            return []
        contig_rows, offsets, packed_entries = idx_tuple

        n_win = m - k_bits + 1
        bits = (d2y > 0.0).astype(np.uint32)
        q_codes = np.zeros(n_win, dtype=np.uint32)
        for b in range(k_bits):
            q_codes |= bits[b : n_win + b] << b

        mask18 = (1 << k_bits) - 1
        obs_idx = np.arange(n_win, dtype=np.int32)
        all_q = np.concatenate([q_codes, (~q_codes) & mask18])
        all_obs = np.concatenate([obs_idx, obs_idx])

        starts = offsets[all_q].astype(np.int64)
        ends = offsets[all_q + 1].astype(np.int64)
        counts = ends - starts
        valid = (counts > 0) & (counts <= 4096)
        if not np.any(valid):
            return []

        sv = starts[valid]
        cv = counts[valid]
        ov = all_obs[valid]
        total = int(cv.sum())
        if total == 0 or total > 4_000_000:
            return []

        cum = np.cumsum(cv)
        g_idx = np.arange(total, dtype=np.int64) - np.repeat(cum - cv, cv) + np.repeat(sv, cv)
        hits = packed_entries[g_idx]
        rep_obs = np.repeat(ov.astype(np.int64), cv)

        h_rpos = (hits >> 10).astype(np.int64)
        h_soff = (hits & 0x3FF).astype(np.int64) * 16
        diag_bias = h_soff - rep_obs + 65536
        vkey = (h_rpos << 20) | (diag_bias & 0xFFFFF)

        _, first_i, v_cnt = np.unique(vkey, return_index=True, return_counts=True)
        keep = np.flatnonzero(v_cnt >= 2)
        if keep.shape[0] == 0:
            return []
        top = keep[np.argsort(-v_cnt[keep])[:max_candidates]]
        out: list[tuple[int, int, int, int]] = []
        for idx in top:
            fi = int(first_i[idx])
            real_row = int(contig_rows[int(h_rpos[fi])])
            out.append((real_row, int(h_soff[fi]), int(rep_obs[fi]), int(v_cnt[idx])))
        return out
