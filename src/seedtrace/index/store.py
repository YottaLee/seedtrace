"""Memory-mapped CSR fingerprint index builder and O(1) lookup store."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from typing import Any, Callable

import numpy as np

from seedtrace.index.fingerprint import (
    MAX_INDEX_ROWS,
    MAX_STREAM_LENGTH,
    NUM_BUCKETS,
    OFFSET_BITS,
    OFFSET_MASK,
    QUANT_BINS,
    QUANT_BITS,
    compute_window_fingerprints,
    compute_window_fingerprints_2d,
    expand_neighborhood_keys,
)
from seedtrace.models import StreamSpec
from seedtrace.streams.catalog import build_seed_list, default_stream_specs
from seedtrace.streams.engines import generate_raw_draws, generate_stream

DEFAULT_PREFIX_COLS = 864
_RADIX_PART_BITS = 6
_RADIX_NUM_PARTS = 1 << _RADIX_PART_BITS          # 64 cache-resident partitions
_RADIX_PART_SHIFT = (2 * QUANT_BITS) - _RADIX_PART_BITS  # 18 low bits per partition
_RADIX_PART_BUCKETS = 1 << _RADIX_PART_SHIFT      # 262,144 buckets (1 MB count table)
_RADIX_PART_MASK = _RADIX_PART_BUCKETS - 1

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


def _compute_diff2_codes_block(s_contig: np.ndarray, anchors: np.ndarray, k_bits: int = 18) -> np.ndarray:
    """Compute 18-bit second-difference sign codes `(num_rows, num_anchors)` uint32."""
    codes = np.zeros((s_contig.shape[0], anchors.shape[0]), dtype=np.uint32)
    for b in range(k_bits):
        d2_b = (
            s_contig[:, anchors + b]
            - np.float32(2.0) * s_contig[:, anchors + b + 1]
            + s_contig[:, anchors + b + 2]
        )
        codes |= (d2_b > np.float32(0.0)).astype(np.uint32) << np.uint32(b)
    return codes


def _finalize_diff2_csr(
    out_dir: Path,
    contig_rows: np.ndarray,
    codes_2d: np.ndarray,
    k_bits: int = 18,
) -> None:
    """Persist compact 18-bit second-difference CSR tables via zero-allocation uint64 in-place sort."""
    n_c, n_anc = codes_2d.shape
    flat_codes = codes_2d.ravel().astype(np.uint64)
    row_pos = np.repeat(np.arange(n_c, dtype=np.uint64), n_anc)
    anc_pos = np.tile(np.arange(n_anc, dtype=np.uint64), n_c)
    packed_val = (row_pos << np.uint64(10)) | anc_pos
    packed64 = (flat_codes << np.uint64(32)) | packed_val
    del flat_codes, row_pos, anc_pos, packed_val
    packed64.sort()

    sorted_codes = (packed64 >> np.uint64(32)).astype(np.int32)
    packed_sorted = (packed64 & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    del packed64

    counts = np.bincount(sorted_codes, minlength=1 << k_bits)
    offsets = np.zeros((1 << k_bits) + 1, dtype=np.uint32)
    offsets[1:] = np.cumsum(counts, dtype=np.uint32)

    np.save(out_dir / "diff2_rows.i32.npy", contig_rows)
    np.save(out_dir / "diff2_offsets.u32.npy", offsets)
    np.save(out_dir / "diff2_entries.u32.npy", packed_sorted)


def _build_group_worker(
    task: tuple[
        int,
        str,
        str,
        list[tuple[int, str]],
        list[int],
        int,
        int,
        np.ndarray,
        str,
    ]
) -> tuple[int, str, np.ndarray]:
    """Worker for one `(engine, distribution)` group: generates draws once, extracts 2D keys, and partitions 64-way."""
    g_idx, eng, dist, member_specs_info, seeds, length, prefix_cols, d2_anchors, tmp_dir_str = task
    tmp_dir = Path(tmp_dir_str)
    num_seeds = len(seeds)
    need_double = any(sm != "contiguous" for _, sm in member_specs_info)
    raw_len = 2 * length if need_double else length

    raw_mat = np.empty((num_seeds, raw_len), dtype=np.float64)
    for s_i, seed in enumerate(seeds):
        raw_mat[s_i, :] = generate_raw_draws(eng, dist, seed, raw_len)

    key_list: list[np.ndarray] = []
    ent_list: list[np.ndarray] = []
    seed_arange = np.arange(num_seeds, dtype=np.int32)

    for spec_idx, stride_mode in member_specs_info:
        if stride_mode == "contiguous":
            vals_2d = raw_mat[:, :length]
        elif stride_mode == "even":
            vals_2d = raw_mat[:, 0::2]
        else:
            vals_2d = raw_mat[:, 1::2]

        pref_chunk_T = np.ascontiguousarray(vals_2d[:, :prefix_cols].T, dtype=np.float32)
        pref_chunk_T.tofile(tmp_dir / f"pref_{spec_idx}.bin")
        del pref_chunk_T

        if stride_mode == "contiguous" and d2_anchors.shape[0] > 0:
            s_f32 = np.ascontiguousarray(vals_2d, dtype=np.float32)
            d2_codes = _compute_diff2_codes_block(s_f32, d2_anchors)
            d2_codes.tofile(tmp_dir / f"d2_{spec_idx}.bin")
            del s_f32, d2_codes

        row_ids = seed_arange + (spec_idx * num_seeds)
        k_s, e_s = compute_window_fingerprints_2d(vals_2d, row_ids)
        if k_s.shape[0] > 0:
            key_list.append(k_s)
            ent_list.append(e_s)

    del raw_mat
    keys_g = np.concatenate(key_list) if len(key_list) > 1 else (key_list[0] if key_list else np.empty(0, dtype=np.uint32))
    ents_g = np.concatenate(ent_list) if len(ent_list) > 1 else (ent_list[0] if ent_list else np.empty(0, dtype=np.uint32))
    del key_list, ent_list

    packed_path = tmp_dir / f"g{g_idx}_packed.u64.bin"
    if keys_g.shape[0] > 0:
        packed_g = (keys_g.astype(np.uint64) << np.uint64(32)) | ents_g.astype(np.uint64)
        del keys_g, ents_g
        packed_g.sort()
        bounds_u64 = np.arange(_RADIX_NUM_PARTS + 1, dtype=np.uint64) << np.uint64(32 + _RADIX_PART_SHIFT)
        splits = np.searchsorted(packed_g, bounds_u64)
        part_counts = np.diff(splits).astype(np.uint64)
        packed_g.tofile(packed_path)
        del packed_g
    else:
        part_counts = np.zeros(_RADIX_NUM_PARTS, dtype=np.uint64)
        packed_path.write_bytes(b"")

    return g_idx, f"{eng}:{dist}", part_counts


def _pwrite_all(fd: int, data: bytes, offset: int) -> None:
    """Positional write helper handling large buffers cleanly across POSIX platforms."""
    view = memoryview(data)
    total = len(view)
    written = 0
    chunk_lim = 64 * 1024 * 1024
    while written < total:
        end = min(total, written + chunk_lim)
        n = os.pwrite(fd, view[written:end], offset + written)
        if n <= 0:
            raise OSError("os.pwrite returned 0 bytes")
        written += n


def _sort_partition_worker(
    task: tuple[int, int, str, np.ndarray, np.ndarray, str, int, int]
) -> tuple[int, np.ndarray]:
    """Read partition `p` across all groups in deterministic spec order, sort in-place as uint64, and pwrite CSR slice."""
    (
        p,
        total_groups,
        tmp_dir_str,
        group_part_starts,
        group_part_counts,
        entries_path_str,
        entries_header_offset,
        global_start_idx,
    ) = task
    n_total = int(np.sum(group_part_counts))
    if n_total == 0:
        return p, np.zeros(_RADIX_PART_BUCKETS, dtype=np.uint32)

    tmp_dir = Path(tmp_dir_str)
    packed64 = np.empty(n_total, dtype=np.uint64)
    cursor = 0
    for g_idx in range(total_groups):
        cnt = int(group_part_counts[g_idx])
        if cnt == 0:
            continue
        byte_off = int(group_part_starts[g_idx]) * 8
        with open(tmp_dir / f"g{g_idx}_packed.u64.bin", "rb") as fp_in:
            fp_in.seek(byte_off)
            packed64[cursor : cursor + cnt] = np.fromfile(fp_in, dtype=np.uint64, count=cnt)
        cursor += cnt

    packed64.sort()

    sorted_k = ((packed64 >> np.uint64(32)) & np.uint64(_RADIX_PART_MASK)).astype(np.int32)
    sorted_e = (packed64 & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    del packed64

    counts_p = np.bincount(sorted_k, minlength=_RADIX_PART_BUCKETS).astype(np.uint32)
    del sorted_k

    fd = os.open(entries_path_str, os.O_RDWR)
    try:
        _pwrite_all(fd, sorted_e.tobytes(), entries_header_offset + global_start_idx * 4)
    finally:
        os.close(fd)

    return p, counts_p


def build_fingerprint_index(
    index_dir: str | Path | None = None,
    preset: str = "standard",
    max_dense_seed: int | None = None,
    extra_seeds: list[int] | None = None,
    stream_length: int | None = None,
    engines: list[str] | None = None,
    include_interleaved: bool | None = None,
    workers: int | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> Path:
    """Build and persist a slim v2 memory-mappable CSR PRNG fingerprint index."""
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
    prefix_cols = min(DEFAULT_PREFIX_COLS, length)

    # Remove stale v1 full-stream and redundant contiguous-cloud cache files if rebuilding in-place
    for stale_name in (
        "streams.f32.npy",
        "contig_cloud_T.f32.npy",
        "contig_cloud_rows.i32.npy",
        "contig_bmin16.f32.npy",
        "contig_bmax16.f32.npy",
    ):
        stale_p = out_dir / stale_name
        if stale_p.is_file():
            try:
                stale_p.unlink()
            except OSError:
                pass

    # Group specs by (engine, distribution) so contiguous/even/odd share a single raw draw generation
    spec_groups_map: dict[tuple[str, str], list[tuple[int, StreamSpec]]] = defaultdict(list)
    for spec_idx, spec in enumerate(specs):
        spec_groups_map[(spec.engine, spec.distribution)].append((spec_idx, spec))
    ordered_groups = list(spec_groups_map.items())
    total_groups = len(ordered_groups)

    k_d2 = 18
    if length >= k_d2 + 6:
        d2_anchors = np.arange(0, length - k_d2 - 2, 16, dtype=np.int32)
        if d2_anchors.shape[0] >= 1024:
            d2_anchors = np.empty(0, dtype=np.int32)
    else:
        d2_anchors = np.empty(0, dtype=np.int32)
    contig_spec_ids = [s_i for s_i, sp in enumerate(specs) if sp.stride_mode == "contiguous"]

    cpu_cnt = max(1, os.cpu_count() or 1)
    if workers is None or workers <= 0:
        eff_workers = min(16, cpu_cnt) if (num_rows * length >= 2_500_000) else 1
    else:
        eff_workers = int(workers) if (num_rows * length >= 500_000) else 1

    # Fast in-process path for compact/test indexes (zero multiprocessing spawn overhead)
    if eff_workers <= 1 and (num_rows * length < 20_000_000):
        prefix_T = np.empty((prefix_cols, num_rows), dtype=np.float32)
        key_chunks: list[np.ndarray] = []
        ent_chunks: list[np.ndarray] = []
        d2_blocks: dict[int, np.ndarray] = {}
        seed_arange = np.arange(num_seeds, dtype=np.int32)

        for g_idx, ((eng, dist), member_specs) in enumerate(ordered_groups, 1):
            if progress_callback is not None:
                progress_callback(g_idx, total_groups, f"{eng}:{dist}")
            need_double = any(sp.stride_mode != "contiguous" for _, sp in member_specs)
            raw_len = 2 * length if need_double else length
            raw_mat = np.empty((num_seeds, raw_len), dtype=np.float64)
            for s_i, seed in enumerate(seeds):
                raw_mat[s_i, :] = generate_raw_draws(eng, dist, seed, raw_len)

            for spec_idx, spec in member_specs:
                if spec.stride_mode == "contiguous":
                    vals_2d = raw_mat[:, :length]
                elif spec.stride_mode == "even":
                    vals_2d = raw_mat[:, 0::2]
                else:
                    vals_2d = raw_mat[:, 1::2]

                r0 = spec_idx * num_seeds
                r1 = r0 + num_seeds
                prefix_T[:, r0:r1] = vals_2d[:, :prefix_cols].T.astype(np.float32)

                if spec.stride_mode == "contiguous" and d2_anchors.shape[0] > 0:
                    d2_blocks[spec_idx] = _compute_diff2_codes_block(
                        np.ascontiguousarray(vals_2d, dtype=np.float32), d2_anchors
                    )

                k_s, e_s = compute_window_fingerprints_2d(vals_2d, seed_arange + r0)
                if k_s.shape[0] > 0:
                    key_chunks.append(k_s)
                    ent_chunks.append(e_s)

        np.save(out_dir / "prefix_T.f32.npy", prefix_T)
        del prefix_T

        if d2_anchors.shape[0] > 0 and contig_spec_ids:
            contig_rows = np.concatenate(
                [np.arange(s_i * num_seeds, (s_i + 1) * num_seeds, dtype=np.int32) for s_i in contig_spec_ids]
            )
            d2_all = np.vstack([d2_blocks[s_i] for s_i in contig_spec_ids])
            _finalize_diff2_csr(out_dir, contig_rows, d2_all, k_bits=k_d2)
            del d2_blocks, d2_all

        if key_chunks:
            all_keys = np.concatenate(key_chunks)
            all_entries = np.concatenate(ent_chunks)
        else:
            all_keys = np.empty(0, dtype=np.uint32)
            all_entries = np.empty(0, dtype=np.uint32)
        del key_chunks, ent_chunks

        packed64 = (all_keys.astype(np.uint64) << np.uint64(32)) | all_entries.astype(np.uint64)
        del all_keys, all_entries
        packed64.sort()

        sorted_keys = (packed64 >> np.uint64(32)).astype(np.int64)
        sorted_entries = (packed64 & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        del packed64

        counts = np.bincount(sorted_keys, minlength=NUM_BUCKETS)
        del sorted_keys

        bucket_offsets = np.empty(NUM_BUCKETS + 1, dtype=np.uint32)
        bucket_offsets[0] = 0
        bucket_offsets[1:] = np.cumsum(counts, dtype=np.uint32)

        np.save(out_dir / "bucket_offsets.u32.npy", bucket_offsets)
        np.save(out_dir / "entries.u32.npy", sorted_entries)
        num_entries_final = int(sorted_entries.shape[0])
    else:
        # Multi-process 64-partition cache-resident radix builder (low peak RAM, zero 292M quicksort)
        tmp_dir = out_dir / f"_build_tmp_{os.getpid()}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            # Schedule multi-spec interleaved groups first (LPT order) to prevent tail worker stragglers
            group_tasks = sorted(
                [
                    (
                        g_idx,
                        eng,
                        dist,
                        [(sp_i, sp.stride_mode) for sp_i, sp in member_specs],
                        seeds,
                        length,
                        prefix_cols,
                        d2_anchors,
                        str(tmp_dir),
                    )
                    for g_idx, ((eng, dist), member_specs) in enumerate(ordered_groups)
                ],
                key=lambda item: -len(item[3]),
            )
            part_matrix = np.zeros((total_groups, _RADIX_NUM_PARTS), dtype=np.uint64)

            if eff_workers >= 2 and total_groups >= 2:
                done_cnt = 0
                with ProcessPoolExecutor(max_workers=min(eff_workers, total_groups)) as pool:
                    fut_map = {pool.submit(_build_group_worker, t): t for t in group_tasks}
                    for fut in as_completed(fut_map):
                        g_idx, g_label, p_cnts = fut.result()
                        part_matrix[g_idx, :] = p_cnts
                        done_cnt += 1
                        if progress_callback is not None:
                            progress_callback(done_cnt, total_groups, g_label)
            else:
                for t in group_tasks:
                    g_idx, g_label, p_cnts = _build_group_worker(t)
                    part_matrix[g_idx, :] = p_cnts
                    if progress_callback is not None:
                        progress_callback(g_idx + 1, total_groups, g_label)

            # Assemble prefix_T.f32.npy sequentially from per-spec transposed blocks
            pref_mm = np.lib.format.open_memmap(
                out_dir / "prefix_T.f32.npy",
                mode="w+",
                dtype=np.float32,
                shape=(prefix_cols, num_rows),
            )
            for spec_idx in range(num_specs):
                r0 = spec_idx * num_seeds
                p_bin = tmp_dir / f"pref_{spec_idx}.bin"
                blk = np.fromfile(p_bin, dtype=np.float32).reshape(prefix_cols, num_seeds)
                pref_mm[:, r0 : r0 + num_seeds] = blk
                p_bin.unlink(missing_ok=True)
            pref_mm.flush()
            del pref_mm

            # Assemble diff2 18-bit CSR index upfront so smooth-curve scans have 0ms cold start
            if d2_anchors.shape[0] > 0 and contig_spec_ids:
                contig_rows = np.concatenate(
                    [np.arange(s_i * num_seeds, (s_i + 1) * num_seeds, dtype=np.int32) for s_i in contig_spec_ids]
                )
                n_anc = int(d2_anchors.shape[0])
                d2_all = np.empty((contig_rows.shape[0], n_anc), dtype=np.uint32)
                cur_c = 0
                for s_i in contig_spec_ids:
                    d2_bin = tmp_dir / f"d2_{s_i}.bin"
                    d2_all[cur_c : cur_c + num_seeds, :] = np.fromfile(d2_bin, dtype=np.uint32).reshape(
                        num_seeds, n_anc
                    )
                    d2_bin.unlink(missing_ok=True)
                    cur_c += num_seeds
                _finalize_diff2_csr(out_dir, contig_rows, d2_all, k_bits=k_d2)
                del d2_all

            # Pre-allocate entries.u32.npy and merge-sort all 64 partitions concurrently
            group_part_starts = np.zeros((total_groups, _RADIX_NUM_PARTS + 1), dtype=np.uint64)
            group_part_starts[:, 1:] = np.cumsum(part_matrix, axis=1)

            part_totals = np.sum(part_matrix, axis=0)
            global_part_starts = np.zeros(_RADIX_NUM_PARTS + 1, dtype=np.uint64)
            global_part_starts[1:] = np.cumsum(part_totals)
            num_entries_final = int(global_part_starts[_RADIX_NUM_PARTS])

            entries_path = out_dir / "entries.u32.npy"
            entries_mm = np.lib.format.open_memmap(
                entries_path,
                mode="w+",
                dtype=np.uint32,
                shape=(num_entries_final,),
            )
            entries_header_offset = int(entries_mm.offset)
            entries_mm.flush()
            del entries_mm

            sort_tasks = [
                (
                    p,
                    total_groups,
                    str(tmp_dir),
                    group_part_starts[:, p].copy(),
                    part_matrix[:, p].copy(),
                    str(entries_path),
                    entries_header_offset,
                    int(global_part_starts[p]),
                )
                for p in range(_RADIX_NUM_PARTS)
            ]

            all_counts = np.zeros(NUM_BUCKETS, dtype=np.uint32)
            if eff_workers >= 2:
                with ProcessPoolExecutor(max_workers=eff_workers) as pool:
                    for p, counts_p in pool.map(_sort_partition_worker, sort_tasks, chunksize=2):
                        b0 = p * _RADIX_PART_BUCKETS
                        all_counts[b0 : b0 + _RADIX_PART_BUCKETS] = counts_p
            else:
                for st in sort_tasks:
                    p, counts_p = _sort_partition_worker(st)
                    b0 = p * _RADIX_PART_BUCKETS
                    all_counts[b0 : b0 + _RADIX_PART_BUCKETS] = counts_p

            bucket_offsets = np.empty(NUM_BUCKETS + 1, dtype=np.uint32)
            bucket_offsets[0] = 0
            bucket_offsets[1:] = np.cumsum(all_counts, dtype=np.uint32)
            np.save(out_dir / "bucket_offsets.u32.npy", bucket_offsets)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    manifest = {
        "format_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "preset": preset,
        "quant_bits": QUANT_BITS,
        "stream_length": length,
        "prefix_cols": prefix_cols,
        "num_rows": num_rows,
        "num_entries": num_entries_final,
        "specs": [s.stream_id for s in specs],
        "seeds": seeds,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_dir


class _VirtualStreamMatrix:
    """Zero-disk virtual `(num_rows, stream_length)` float32 view backed by `prefix_T` + on-demand C replay."""

    def __init__(self, index: FingerprintIndex) -> None:
        self._index = index
        self.shape = (index.num_rows, index.stream_length)
        self.ndim = 2
        self.dtype = np.dtype(np.float32)

    def __len__(self) -> int:
        return self._index.num_rows

    def __array__(self, dtype: Any = None) -> np.ndarray:
        out = self[:, :]
        return out.astype(dtype, copy=False) if dtype is not None else out

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, tuple):
            if len(item) == 1:
                row_sel, col_sel = item[0], slice(None)
            elif len(item) == 2:
                row_sel, col_sel = item
            else:
                raise IndexError("Too many indices for 2D stream matrix")
        else:
            row_sel, col_sel = item, slice(None)

        pref_T = self._index.get_prefix_T(self._index.prefix_cols)
        p_cols = int(pref_T.shape[0])
        full_len = self._index.stream_length

        # Determine upper column bound needed
        if isinstance(col_sel, slice):
            _, stop, _ = col_sel.indices(full_len)
            max_col = stop
        elif isinstance(col_sel, (int, np.integer)):
            c_idx = int(col_sel)
            if c_idx < 0:
                c_idx += full_len
            max_col = c_idx + 1
        else:
            c_arr = np.asarray(col_sel, dtype=np.int64)
            c_arr = np.where(c_arr < 0, c_arr + full_len, c_arr)
            max_col = int(np.max(c_arr)) + 1 if c_arr.size > 0 else 0

        if max_col <= p_cols:
            return pref_T.T[row_sel, col_sel]

        max_col = min(full_len, max(1, max_col))
        if isinstance(row_sel, (int, np.integer)):
            r_i = int(row_sel)
            if r_i < 0:
                r_i += self._index.num_rows
            spec, seed = self._index.row_to_spec_seed(r_i)
            row_vec = generate_stream(spec, seed, max_col).astype(np.float32)
            return row_vec[col_sel]

        if isinstance(row_sel, slice):
            row_indices = np.arange(*row_sel.indices(self._index.num_rows), dtype=np.int32)
        else:
            r_raw = np.asarray(row_sel)
            if r_raw.dtype == bool:
                row_indices = np.flatnonzero(r_raw).astype(np.int32)
            else:
                row_indices = r_raw.astype(np.int32, copy=False)
                row_indices = np.where(row_indices < 0, row_indices + self._index.num_rows, row_indices)

        mat = np.empty((row_indices.shape[0], max_col), dtype=np.float32)
        # Share raw draws when multiple requested rows share (engine, distribution, seed)
        grouped: dict[tuple[str, str, int], list[tuple[int, str]]] = defaultdict(list)
        for out_i, r_i in enumerate(row_indices.tolist()):
            sp, sd = self._index.row_to_spec_seed(r_i)
            grouped[(sp.engine, sp.distribution, sd)].append((out_i, sp.stride_mode))
        for (eng, dist, sd), members in grouped.items():
            need_dbl = any(sm != "contiguous" for _, sm in members)
            raw = generate_raw_draws(eng, dist, sd, 2 * max_col if need_dbl else max_col).astype(np.float32)
            for out_i, sm in members:
                if sm == "contiguous":
                    mat[out_i, :] = raw[:max_col]
                elif sm == "even":
                    mat[out_i, :] = raw[0 : 2 * max_col : 2]
                else:
                    mat[out_i, :] = raw[1 : 2 * max_col : 2]
        return mat[:, col_sel]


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
        self.format_version: int = int(self.manifest.get("format_version", 1))
        self.prefix_cols: int = int(
            self.manifest.get("prefix_cols", min(DEFAULT_PREFIX_COLS, self.stream_length))
        )

        self.bucket_offsets: np.ndarray = np.load(
            self.index_dir / "bucket_offsets.u32.npy", mmap_mode="r"
        )
        self.entries: np.ndarray = np.load(self.index_dir / "entries.u32.npy", mmap_mode="r")
        self._prefix_T_cache: np.ndarray | None = None
        self._contig_cloud_T_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._diff2_index: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

        legacy_streams_p = self.index_dir / "streams.f32.npy"
        if legacy_streams_p.is_file():
            self._legacy_streams_mm: np.ndarray | None = np.load(legacy_streams_p, mmap_mode="r")
            self.streams: Any = self._legacy_streams_mm
        else:
            self._legacy_streams_mm = None
            if self.stream_length <= self.prefix_cols:
                self.streams = self.get_prefix_T(self.stream_length).T
            else:
                self.streams = _VirtualStreamMatrix(self)

    def get_prefix_T(self, cols: int = DEFAULT_PREFIX_COLS) -> np.ndarray:
        """Return a C-contiguous `(w, num_rows)` memory-mapped float32 prefix matrix (`<0.5ms` cold load, zero-copy row slices)."""
        w = min(cols, self.prefix_cols, self.stream_length)
        if self._prefix_T_cache is None or self._prefix_T_cache.shape[0] < w:
            cap = min(max(w, self.prefix_cols), self.stream_length)
            pt_path = self.index_dir / "prefix_T.f32.npy"
            loaded_T: np.ndarray | None = None
            if pt_path.is_file():
                try:
                    mm_t = np.load(pt_path, mmap_mode="r")
                    if mm_t.ndim == 2 and mm_t.shape[1] == self.num_rows and mm_t.shape[0] >= w:
                        loaded_T = mm_t
                except Exception:
                    loaded_T = None
            if loaded_T is None:
                if self._legacy_streams_mm is not None:
                    arr_t = np.ascontiguousarray(self._legacy_streams_mm[:, :cap].T, dtype=np.float32)
                else:
                    arr_t = np.ascontiguousarray(self.streams[:, :cap].T, dtype=np.float32)
                try:
                    tmp_p = self.index_dir / f"prefix_T.{os.getpid()}.tmp.npy"
                    np.save(tmp_p, arr_t)
                    os.replace(tmp_p, pt_path)
                    loaded_T = np.load(pt_path, mmap_mode="r")
                except OSError:
                    loaded_T = arr_t
            self._prefix_T_cache = loaded_T
        return self._prefix_T_cache[:w, :]

    def get_prefix_block(self, cols: int = DEFAULT_PREFIX_COLS) -> np.ndarray:
        """Return `(num_rows, w)` view backed by `prefix_T.f32.npy`."""
        return self.get_prefix_T(cols).T

    def get_contiguous_cloud_T(
        self, cols: int = DEFAULT_PREFIX_COLS
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(contig_rows_i32, contig_T_f32, block_min16, block_max16)` in RAM without bloating index disk."""
        w = min(cols, self.stream_length)
        if self._contig_cloud_T_cache is not None and self._contig_cloud_T_cache[1].shape[0] >= w:
            return self._contig_cloud_T_cache

        contig_spec_ids = [s_idx for s_idx, sp in enumerate(self.specs) if sp.stride_mode == "contiguous"]
        if not contig_spec_ids:
            empty_r = np.empty(0, dtype=np.int32)
            empty_m = np.empty((0, 0), dtype=np.float32)
            return empty_r, empty_m, empty_m, empty_m

        row_blocks = [
            np.arange(s_idx * self.num_seeds, (s_idx + 1) * self.num_seeds, dtype=np.int32)
            for s_idx in contig_spec_ids
        ]
        contig_rows = np.concatenate(row_blocks)
        pref_T = self.get_prefix_T(self.prefix_cols)
        p_cols = int(pref_T.shape[0])
        cap = min(max(w, p_cols), self.stream_length)

        c_t = np.empty((cap, contig_rows.shape[0]), dtype=np.float32)
        if cap <= p_cols:
            cursor = 0
            for s_idx in contig_spec_ids:
                r0 = s_idx * self.num_seeds
                c_t[:, cursor : cursor + self.num_seeds] = pref_T[:cap, r0 : r0 + self.num_seeds]
                cursor += self.num_seeds
        elif self._legacy_streams_mm is not None:
            cursor = 0
            for s_idx in contig_spec_ids:
                r0 = s_idx * self.num_seeds
                c_t[:, cursor : cursor + self.num_seeds] = self._legacy_streams_mm[
                    r0 : r0 + self.num_seeds, :cap
                ].T
                cursor += self.num_seeds
        else:
            cursor = 0
            for s_idx in contig_spec_ids:
                sp = self.specs[s_idx]
                for sd_i, sd in enumerate(self.seeds):
                    c_t[:, cursor + sd_i] = generate_raw_draws(sp.engine, sp.distribution, sd, cap).astype(
                        np.float32
                    )
                cursor += self.num_seeds

        n_b = cap // 16
        if n_b > 0:
            reshaped = c_t[: n_b * 16, :].reshape(n_b, 16, contig_rows.shape[0])
            bmin_arr = np.ascontiguousarray(reshaped.min(axis=1))
            bmax_arr = np.ascontiguousarray(reshaped.max(axis=1))
        else:
            bmin_arr = np.empty((0, contig_rows.shape[0]), dtype=np.float32)
            bmax_arr = bmin_arr

        self._contig_cloud_T_cache = (contig_rows, c_t, bmin_arr, bmax_arr)
        return self._contig_cloud_T_cache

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

        # In i.i.d. PRNG streams, 22/24 (91.7%) of 4-tuples have >=1 turning point; smooth curves pile into monotonic buckets
        arr_v = np.asarray(values, dtype=np.float64)
        d01 = arr_v[obs_offs + 1] - arr_v[obs_offs]
        d12 = arr_v[obs_offs + 2] - arr_v[obs_offs + 1]
        d23 = arr_v[obs_offs + 3] - arr_v[obs_offs + 2]
        non_mono = ~(
            ((d01 >= 0.0) & (d12 >= 0.0) & (d23 >= 0.0))
            | ((d01 <= 0.0) & (d12 <= 0.0) & (d23 <= 0.0))
        )
        n_nm = int(np.count_nonzero(non_mono))
        if radius >= 6:
            if n_nm < 3:
                return []
            obs_offs = obs_offs[non_mono]
            q1 = q1[non_mono]
            q2 = q2[non_mono]
        elif obs_offs.shape[0] > 64 and n_nm < int(0.35 * obs_offs.shape[0]):
            if n_nm < 3:
                return []
            obs_offs = obs_offs[non_mono]
            q1 = q1[non_mono]
            q2 = q2[non_mono]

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

        # Fast CSR variable-slice gather via contiguous memcpy slabs + uint64 in-place sort
        if starts_v.shape[0] <= 2048:
            ends_v = starts_v + counts_v
            entries_ref = self.entries
            hit_entries = np.concatenate(
                [entries_ref[s:e] for s, e in zip(starts_v.tolist(), ends_v.tolist())]
            )
        else:
            cum = np.cumsum(counts_v, dtype=np.int64)
            group_starts = cum - counts_v
            flat_offsets = np.arange(total, dtype=np.int64) - np.repeat(group_starts, counts_v)
            entry_idx = np.repeat(starts_v, counts_v) + flat_offsets
            hit_entries = self.entries[entry_idx]

        max_obs_val = int(obs_v.max())
        if max_obs_val < 262144 and self.num_rows < (1 << 27):
            hit_obs_u64 = np.repeat(obs_v.astype(np.uint64), counts_v)
            rows_u64 = (hit_entries >> np.uint32(OFFSET_BITS)).astype(np.uint64)
            soffs_u64 = (hit_entries & np.uint32(OFFSET_MASK)).astype(np.uint64)
            diag_bias = (soffs_u64 + np.uint64(262144)) - hit_obs_u64
            # Pack (row: 27b | diag_bias: 19b | obs_off: 18b) so in-place sort groups diagonals & puts min obs_off first
            packed64 = (
                (rows_u64 << np.uint64(37))
                | ((diag_bias & np.uint64(0x7FFFF)) << np.uint64(18))
                | (hit_obs_u64 & np.uint64(0x3FFFF))
            )
            del hit_entries, hit_obs_u64, rows_u64, soffs_u64, diag_bias
            packed64.sort()

            if total == 1:
                p0 = int(packed64[0])
                r0 = p0 >> 37
                d0 = ((p0 >> 18) & 0x7FFFF) - 262144
                o0 = p0 & 0x3FFFF
                return [(r0, o0 + d0, o0, 1)]

            diag_ids = packed64 >> np.uint64(18)
            same = diag_ids[1:] == diag_ids[:-1]

            # Extract all multi-vote diagonals (vote_count >= 2) without allocating O(total) singleton indices
            multi_start_mask = np.empty(total - 1, dtype=bool)
            multi_start_mask[0] = same[0]
            if total > 2:
                multi_start_mask[1:] = same[1:] & (~same[:-1])
            run_starts = np.flatnonzero(multi_start_mask)

            results: list[tuple[int, int, int, int]] = []
            if run_starts.shape[0] > 0:
                multi_end_mask = np.empty(total - 1, dtype=bool)
                if total > 2:
                    multi_end_mask[:-1] = same[:-1] & (~same[1:])
                multi_end_mask[-1] = same[-1]
                run_ends = np.flatnonzero(multi_end_mask) + 1
                multi_counts = (run_ends - run_starts) + 1

                first_packed = packed64[run_starts]
                m_obs = (first_packed & np.uint64(0x3FFFF)).astype(np.int64)
                m_diag = ((first_packed >> np.uint64(18)) & np.uint64(0x7FFFF)).astype(np.int64) - 262144
                m_soffs = m_obs + m_diag
                m_rows = (first_packed >> np.uint64(37)).astype(np.int64)

                m_order = np.argsort(-multi_counts * 100000 + m_soffs)[:max_candidates]
                for idx in m_order.tolist():
                    results.append(
                        (
                            int(m_rows[idx]),
                            int(m_soffs[idx]),
                            int(m_obs[idx]),
                            int(multi_counts[idx]),
                        )
                    )

            need_single = max_candidates - len(results)
            # Only collect 1-vote fallback anchors when multi-vote diagonals didn't fill max_candidates (and not huge wide-radius noise)
            if need_single > 0 and not (radius >= 3 and total > 200_000):
                single_mask = np.ones(total, dtype=bool)
                single_mask[:-1] &= ~same
                single_mask[1:] &= ~same
                single_packed = packed64[single_mask]
                n_sing = int(single_packed.shape[0])
                if n_sing > 0:
                    s_obs = (single_packed & np.uint64(0x3FFFF)).astype(np.int64)
                    s_diag = ((single_packed >> np.uint64(18)) & np.uint64(0x7FFFF)).astype(np.int64) - 262144
                    s_soffs = s_obs + s_diag
                    if n_sing > need_single:
                        part = np.argpartition(s_soffs, need_single)[:need_single]
                        s_order = part[np.argsort(s_soffs[part])]
                    else:
                        s_order = np.argsort(s_soffs)
                    for idx in s_order.tolist():
                        p_val = int(single_packed[idx])
                        results.append(
                            (
                                p_val >> 37,
                                int(s_soffs[idx]),
                                int(s_obs[idx]),
                                1,
                            )
                        )
            return results

        hit_obs = np.repeat(obs_v.astype(np.int64), counts_v)
        hit_rows, hit_stream_offs = unpack_entries(hit_entries)
        rows64 = hit_rows.astype(np.int64)
        soffs64 = hit_stream_offs.astype(np.int64)
        diag_bias_fb = soffs64 - hit_obs + 65536
        vote_keys = (rows64 << 20) | (diag_bias_fb & 0xFFFFF)
        _, first_idx, vote_counts = np.unique(
            vote_keys, return_index=True, return_counts=True
        )
        anchor_soffs = soffs64[first_idx]
        rank_order = np.argsort(-vote_counts * 100000 + anchor_soffs)[:max_candidates]
        return [
            (
                int(rows64[int(first_idx[idx])]),
                int(soffs64[int(first_idx[idx])]),
                int(hit_obs[int(first_idx[idx])]),
                int(vote_counts[idx]),
            )
            for idx in rank_order
        ]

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

        # On very long curves (>640 windows), sample up to 10 evenly spaced 64-window contiguous chunks
        # (every 64-window chunk steps through 4 consecutive stride-16 stream anchors regardless of phase)
        if n_win > 640:
            n_chunks = 10
            chunk_len = 64
            chunk_starts = np.linspace(0, n_win - chunk_len, n_chunks, dtype=np.int32)
            obs_idx = np.concatenate(
                [np.arange(int(cs), int(cs) + chunk_len, dtype=np.int32) for cs in chunk_starts]
            )
            obs_idx = np.unique(obs_idx)
        else:
            obs_idx = np.arange(n_win, dtype=np.int32)

        q_codes = np.zeros(obs_idx.shape[0], dtype=np.uint32)
        popcnt = np.zeros(obs_idx.shape[0], dtype=np.int32)
        for b in range(k_bits):
            bit_b = bits[obs_idx + b]
            q_codes |= bit_b << np.uint32(b)
            popcnt += bit_b.astype(np.int32)

        # Drop degenerate constant-curvature runs (all-0 / all-1 / single-flip) that only hit dense noise buckets
        informative = (popcnt >= 2) & (popcnt <= (k_bits - 2))
        if not np.any(informative):
            return []
        q_codes = q_codes[informative]
        obs_idx = obs_idx[informative]

        mask18 = np.uint32((1 << k_bits) - 1)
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
        if total < 2 or total > 4_000_000:
            return []

        if sv.shape[0] <= 2048:
            ev = sv + cv
            hits = np.concatenate([packed_entries[s:e] for s, e in zip(sv.tolist(), ev.tolist())])
        else:
            cum = np.cumsum(cv, dtype=np.int64)
            g_idx = np.arange(total, dtype=np.int64) - np.repeat(cum - cv, cv) + np.repeat(sv, cv)
            hits = packed_entries[g_idx]

        rep_obs = np.repeat(ov.astype(np.uint64), cv)
        h_rpos = (hits >> np.uint32(10)).astype(np.uint64)
        h_soff = ((hits & np.uint32(0x3FF)).astype(np.uint64)) * np.uint64(16)
        diag_bias = (h_soff + np.uint64(262144)) - rep_obs
        p64 = (
            (h_rpos << np.uint64(37))
            | ((diag_bias & np.uint64(0x7FFFF)) << np.uint64(18))
            | (rep_obs & np.uint64(0x3FFFF))
        )
        del hits, rep_obs, h_rpos, h_soff, diag_bias
        p64.sort()

        d_ids = p64 >> np.uint64(18)
        same = d_ids[1:] == d_ids[:-1]
        if not np.any(same):
            return []

        m_start = np.empty(total - 1, dtype=bool)
        m_start[0] = same[0]
        if total > 2:
            m_start[1:] = same[1:] & (~same[:-1])
        r_starts = np.flatnonzero(m_start)
        if r_starts.shape[0] == 0:
            return []

        m_end = np.empty(total - 1, dtype=bool)
        if total > 2:
            m_end[:-1] = same[:-1] & (~same[1:])
        m_end[-1] = same[-1]
        r_ends = np.flatnonzero(m_end) + 1
        v_cnt = (r_ends - r_starts) + 1

        top_k = np.argsort(-v_cnt)[:max_candidates]
        out: list[tuple[int, int, int, int]] = []
        for idx in top_k.tolist():
            fp = int(p64[int(r_starts[idx])])
            rpos = fp >> 37
            d_val = ((fp >> 18) & 0x7FFFF) - 262144
            o_val = fp & 0x3FFFF
            real_row = int(contig_rows[rpos])
            out.append((real_row, o_val + d_val, o_val, int(v_cnt[idx])))
        return out
