"""Command-line interface for seedtrace."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any

from seedtrace.demo import generate_demo_suite
from seedtrace.extractors.dispatcher import extract_from_targets
from seedtrace.index.store import (
    PRESET_CONFIGS,
    FingerprintIndex,
    build_fingerprint_index,
    resolve_index_dir,
)
from seedtrace.match.scanner import SeriesScanner
from seedtrace.models import ExtractedSeries, TargetScanResult, VerifiedHit
from seedtrace.replay import format_verification_table, generate_replay_script
from seedtrace.streams.engines import ALL_ENGINES


def _make_tty_progress(quiet: bool) -> tuple[bool, Any, Any]:
    """Return `(active, update_fn, clear_fn)` for single-line stderr progress on interactive TTYs."""
    active = bool(not quiet and hasattr(sys.stderr, "isatty") and sys.stderr.isatty())

    def _update(msg: str) -> None:
        if active:
            trimmed = msg[:96].ljust(96)
            sys.stderr.write(f"\r{trimmed}")
            sys.stderr.flush()

    def _clear() -> None:
        if active:
            sys.stderr.write("\r" + (" " * 98) + "\r")
            sys.stderr.flush()

    return active, _update, _clear


def _print_hits_summary(result: TargetScanResult, show_subthreshold: bool = False) -> None:
    print(
        f"Scanned {result.files_scanned} file(s) | "
        f"{result.series_extracted} series extracted ({result.series_tested} testable) | "
        f"threshold={result.threshold_bits:.1f} net bits | "
        f"{len(result.hits)} hit(s) | {result.elapsed_sec:.2f}s"
    )
    if result.hits:
        print("")
        header = (
            f"{'#':>3} | {'tier':<6} | {'net_bits':>8} | {'mode':<21} | "
            f"{'stream':<31} | {'seed':>9} | {'off':>5} | {'n':>4} | {'locator'}"
        )
        print(header)
        print("-" * min(130, len(header) + 28))
        for idx, h in enumerate(result.hits):
            partner_tag = " [2D]" if h.paired_2d_partner else ""
            loc_str = f"{Path(h.source_path).name}: {h.locator}{partner_tag}"
            print(
                f"{idx:3d} | {h.confidence_tier:<6} | {h.net_bits:8.2f} | {h.match_mode:<21} | "
                f"{h.stream_id:<31} | {h.seed:9d} | {h.stream_offset:5d} | {h.obs_count:4d} | {loc_str}"
            )
    else:
        print("No statistically significant PRNG matches above threshold.")

    if show_subthreshold and result.subthreshold_hits:
        print(f"\nSub-threshold candidates ({len(result.subthreshold_hits)}):")
        for h in result.subthreshold_hits[:10]:
            print(
                f"  net_bits={h.net_bits:6.2f}  {h.stream_id}  seed={h.seed}  "
                f"off={h.stream_offset}  n={h.obs_count}  {Path(h.source_path).name}: {h.locator}"
            )


def _write_hits_csv(path: Path, hits: list[VerifiedHit]) -> None:
    fieldnames = [
        "rank",
        "confidence_tier",
        "net_bits",
        "fwer_bound",
        "source_path",
        "format_type",
        "locator",
        "engine",
        "distribution",
        "stride_mode",
        "seed",
        "match_mode",
        "stream_offset",
        "raw_draw_offset",
        "raw_draw_stride",
        "obs_start",
        "obs_count",
        "intercept",
        "scale",
        "trend_slope",
        "pearson_r",
        "rel_rmse",
        "max_abs_err",
        "paired_2d_partner",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rank, h in enumerate(hits):
            row = {k: getattr(h, k) for k in fieldnames if k != "rank"}
            row["rank"] = rank
            writer.writerow(row)


def _write_markdown_bundle(out_dir: Path, result: TargetScanResult) -> list[Path]:
    """Write a complete audit bundle (`report.json`, `hits.csv`, `report.md`, and `replays/*`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    json_p = out_dir / "report.json"
    json_p.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    written.append(json_p)

    csv_p = out_dir / "hits.csv"
    _write_hits_csv(csv_p, result.hits)
    written.append(csv_p)

    replay_dir = out_dir / "replays"
    replay_links: list[str] = []
    if result.hits:
        replay_dir.mkdir(parents=True, exist_ok=True)
        for idx, hit in enumerate(result.hits):
            py_p = replay_dir / f"replay_hit{idx}.py"
            py_p.write_text(generate_replay_script(hit, language="python"), encoding="utf-8")
            written.append(py_p)
            rel_links = [f"[Python](replays/{py_p.name})"]
            if hit.engine == "r_mt19937":
                r_p = replay_dir / f"replay_hit{idx}.R"
                r_p.write_text(generate_replay_script(hit, language="r"), encoding="utf-8")
                written.append(r_p)
                rel_links.append(f"[R](replays/{r_p.name})")
            elif hit.engine == "matlab_mt19937" or (
                hit.engine == "numpy_mt19937" and hit.distribution == "uniform"
            ):
                m_p = replay_dir / f"replay_hit{idx}.m"
                m_p.write_text(generate_replay_script(hit, language="matlab"), encoding="utf-8")
                written.append(m_p)
                rel_links.append(f"[MATLAB](replays/{m_p.name})")
            replay_links.append(" / ".join(rel_links))

    md_lines: list[str] = [
        "# seedtrace Forensic Audit Report",
        "",
        f"- **Target**: `{result.target_path}`",
        f"- **Files Scanned**: `{result.files_scanned}`",
        f"- **Series Extracted / Tested**: `{result.series_extracted}` / `{result.series_tested}`",
        f"- **Threshold**: `{result.threshold_bits:.1f}` net bits",
        f"- **Verified Hits**: **`{len(result.hits)}`** (`{result.elapsed_sec:.2f}s`)",
        "",
    ]
    if result.hits:
        md_lines.extend(
            [
                "## Verified PRNG Hits",
                "",
                "| # | Tier | Net Bits | Mode | Stream | Seed | Offset | Count | Locator | Replay |",
                "|---:|:---|---:|:---|:---|---:|---:|---:|:---|:---|",
            ]
        )
        for idx, h in enumerate(result.hits):
            loc_str = f"`{Path(h.source_path).name}`: {h.locator}"
            md_lines.append(
                f"| {idx} | `{h.confidence_tier}` | **{h.net_bits:.2f}** | `{h.match_mode}` | "
                f"`{h.stream_id}` | `{h.seed}` | `{h.raw_draw_offset}` | `{h.obs_count}` | "
                f"{loc_str} | {replay_links[idx]} |"
            )
        md_lines.extend(["", "## Sample Draw-by-Draw Verifications", ""])
        for idx, h in enumerate(result.hits[:10]):
            md_lines.extend(
                [
                    f"### Hit #{idx} — `{Path(h.source_path).name}` ({h.locator})",
                    "",
                    "```text",
                    format_verification_table(h, max_rows=10),
                    "```",
                    "",
                ]
            )
    else:
        md_lines.append("No statistically significant fixed-seed PRNG matches above threshold.")

    md_p = out_dir / "report.md"
    md_p.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    written.append(md_p)
    return written


def _cmd_index(args: argparse.Namespace) -> int:
    idx_dir = resolve_index_dir(args.index_dir)
    if args.info:
        idx = FingerprintIndex(idx_dir)
        m = idx.manifest
        print(f"Index directory : {idx.index_dir}")
        print(f"Preset          : {m.get('preset')}")
        print(f"Created at      : {m.get('created_at')}")
        print(f"Stream specs    : {idx.num_specs}")
        print(f"Seeds indexed   : {idx.num_seeds}")
        print(f"Stream length   : {idx.stream_length}")
        print(f"Total rows      : {idx.num_rows}")
        print(f"Fingerprints    : {idx.num_entries:,}")
        return 0

    engines = [e.strip() for e in args.engines.split(",") if e.strip()] if args.engines else None
    if engines:
        unknown = [e for e in engines if e not in ALL_ENGINES]
        if unknown:
            print(f"Error: unknown engine(s): {unknown}. Valid: {ALL_ENGINES}", file=sys.stderr)
            return 2

    extra_seeds: list[int] | None = None
    if args.extra_seeds:
        extra_seeds = [int(tok.strip()) for tok in args.extra_seeds.split(",") if tok.strip()]

    _, update_prog, clear_prog = _make_tty_progress(getattr(args, "quiet", False))
    t0 = time.perf_counter()
    built_dir = build_fingerprint_index(
        index_dir=idx_dir,
        preset=args.preset,
        max_dense_seed=args.max_seed,
        extra_seeds=extra_seeds,
        stream_length=args.stream_len,
        engines=engines,
        include_interleaved=not args.no_interleaved,
        workers=getattr(args, "workers", 0),
        progress_callback=lambda cur, tot, label: update_prog(
            f"[{cur}/{tot}] Indexing {label} ({args.preset} preset)..."
        ),
    )
    clear_prog()
    dt = time.perf_counter() - t0
    idx = FingerprintIndex(built_dir)
    print(
        f"Built index at {built_dir} in {dt:.2f}s "
        f"({idx.num_specs} streams x {idx.num_seeds} seeds x {idx.stream_length} draws = "
        f"{idx.num_entries:,} 4-point fingerprints)."
    )
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    idx_dir = resolve_index_dir(args.index_dir)
    manifest_file = idx_dir / "manifest.json"
    _, update_prog, clear_prog = _make_tty_progress(args.quiet)

    if not manifest_file.is_file():
        if not args.no_auto_build:
            preset_to_use = args.preset or args.auto_preset
            if not args.quiet:
                print(
                    f"First run: building '{preset_to_use}' PRNG fingerprint index at {idx_dir}...",
                    file=sys.stderr,
                )
            t_b0 = time.perf_counter()
            build_fingerprint_index(
                index_dir=idx_dir,
                preset=preset_to_use,
                progress_callback=lambda cur, tot, label: update_prog(
                    f"[{cur}/{tot}] Indexing {label}..."
                ),
            )
            clear_prog()
            if not args.quiet:
                print(
                    f"Index ready in {time.perf_counter() - t_b0:.1f}s.",
                    file=sys.stderr,
                )
        else:
            print(
                f"Error: index not found at {idx_dir}. "
                "Run `seedtrace index` first or omit `--no-auto-build`.",
                file=sys.stderr,
            )
            return 2

    index = FingerprintIndex(idx_dir)
    resolved_targets = [str(Path(raw_t).expanduser().resolve()) for raw_t in args.targets]
    scan_workers = getattr(args, "workers", 1)
    files_scanned, series_list = extract_from_targets(
        args.targets,
        workers=scan_workers,
        progress_callback=lambda cur, tot, name: update_prog(
            f"[{cur}/{tot}] Extracting numeric sequences from {name}..."
        ),
    )
    clear_prog()

    target_label = (
        resolved_targets[0]
        if len(resolved_targets) == 1
        else f"{resolved_targets[0]} (+{len(resolved_targets) - 1} more)"
    )

    scanner = SeriesScanner(
        index=index,
        min_net_bits=args.min_bits,
        enable_rounded_pass=not args.no_rounded,
        enable_trend_pass=not args.no_trend,
        enable_order_free_pass=not args.no_order_free,
        neighborhood_radius=args.radius,
    )
    result = scanner.scan_collection(
        target_path=target_label,
        files_scanned=files_scanned,
        series_list=series_list,
        auto_threshold=not args.no_auto_threshold,
        workers=scan_workers,
        progress_callback=lambda cur, tot, loc, h_cnt: update_prog(
            f"[{cur}/{tot}] Scanning {loc[:48]} ({h_cnt} hit(s))..."
        ),
    )
    clear_prog()

    _print_hits_summary(result, show_subthreshold=args.show_subthreshold)

    # Cache latest scan report so `seedtrace replay` works immediately without arguments
    last_cache_p = idx_dir / "last_scan.json"
    try:
        last_cache_p.parent.mkdir(parents=True, exist_ok=True)
        last_cache_p.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    except OSError:
        pass

    if args.out_dir:
        bundle_dir = Path(args.out_dir).expanduser().resolve()
        _write_markdown_bundle(bundle_dir, result)
        print(
            f"\nSaved audit bundle (report.md, report.json, hits.csv"
            f"{', replays/' if result.hits else ''}) to {bundle_dir}"
        )

    if args.out_json:
        out_p = Path(args.out_json).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        print(f"\nSaved JSON scan report to {out_p}")

    if args.out_csv:
        csv_p = Path(args.out_csv).expanduser().resolve()
        _write_hits_csv(csv_p, result.hits)
        print(f"Saved CSV hits table to {csv_p}")

    if result.hits and not args.out_dir and not args.quiet:
        print(
            "\nTip: run `seedtrace replay` (or `seedtrace replay --hit 0 --out replay.py`) "
            "to inspect draws & export standalone reproduction code."
        )

    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    if args.scan_json:
        report_path = Path(args.scan_json).expanduser().resolve()
    else:
        report_path = resolve_index_dir(args.index_dir) / "last_scan.json"
        if not report_path.is_file():
            print(
                "Error: no cached scan found. Run `seedtrace scan <target>` first or pass a JSON report path.",
                file=sys.stderr,
            )
            return 2
    data = json.loads(report_path.read_text(encoding="utf-8"))
    result = TargetScanResult.from_dict(data)

    filtered = result.hits
    if args.min_bits is not None:
        filtered = [h for h in filtered if h.net_bits >= args.min_bits]
    if args.engine:
        filtered = [h for h in filtered if h.engine == args.engine]
    if args.tier:
        filtered = [h for h in filtered if h.confidence_tier == args.tier]

    result.hits = filtered
    _print_hits_summary(result, show_subthreshold=args.show_subthreshold)

    if args.out_csv:
        csv_p = Path(args.out_csv).expanduser().resolve()
        _write_hits_csv(csv_p, filtered)
        print(f"\nExported {len(filtered)} hit(s) to {csv_p}")
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    if args.scan_json:
        report_path = Path(args.scan_json).expanduser().resolve()
    else:
        report_path = resolve_index_dir(args.index_dir) / "last_scan.json"
        if not report_path.is_file():
            print(
                "Error: no cached scan found. Run `seedtrace scan <target>` first or pass a JSON report path.",
                file=sys.stderr,
            )
            return 2
    data = json.loads(report_path.read_text(encoding="utf-8"))
    result = TargetScanResult.from_dict(data)

    if not result.hits:
        print("Scan report contains zero hits.", file=sys.stderr)
        return 1
    if not (0 <= args.hit < len(result.hits)):
        print(
            f"Error: --hit {args.hit} out of range (0..{len(result.hits) - 1}).",
            file=sys.stderr,
        )
        return 2

    hit = result.hits[args.hit]
    obs_vals = None
    paired_vals = None
    # Reload full observed series if the source file is still present locally
    src_file = Path(hit.source_path.split("!/")[0])
    if src_file.exists():
        try:
            _, extracted = extract_from_target(src_file)
            for s in extracted:
                if s.series_id == hit.series_id or s.locator == hit.locator:
                    obs_vals = s.values
                    paired_vals = s.paired_values
                    break
        except Exception:
            pass

    print(
        format_verification_table(
            hit,
            observed_values=obs_vals,
            paired_x_values=paired_vals,
            max_rows=args.max_rows,
        )
    )

    if args.out:
        script_text = generate_replay_script(hit, language=args.lang)
        out_p = Path(args.out).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(script_text, encoding="utf-8")
        print(f"\nWrote standalone {args.lang} reproduction script to {out_p}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    files = generate_demo_suite(args.out_dir)
    print(f"Generated {len(files)} demo test files in {Path(args.out_dir).resolve()}:")
    for f in files:
        print(f"  - {f.name}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="seedtrace",
        description="Forensic detection of fixed-seed PRNG streams in tables, spreadsheets, SVG, and PDF vector plots.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # index
    p_idx = sub.add_parser("index", help="Build or inspect the local PRNG fingerprint index.")
    p_idx.add_argument("--index-dir", default=None, help="Custom index directory (default: ~/.cache/seedtrace/index).")
    p_idx.add_argument("--preset", choices=tuple(PRESET_CONFIGS), default="standard", help="Index size preset.")
    p_idx.add_argument("--max-seed", type=int, default=None, help="Override dense seed upper bound (0..N).")
    p_idx.add_argument("--extra-seeds", default=None, help="Comma-separated additional integer seeds.")
    p_idx.add_argument("--stream-len", type=int, default=None, help="Draws per stream row (16..16384).")
    p_idx.add_argument("--engines", default=None, help=f"Comma-separated subset of engines ({','.join(ALL_ENGINES)}).")
    p_idx.add_argument("--no-interleaved", action="store_true", help="Skip even/odd interleaved 2D sub-streams.")
    p_idx.add_argument("-w", "--workers", type=int, default=0, help="Worker processes for parallel index build (0 = auto multi-core).")
    p_idx.add_argument("--info", action="store_true", help="Print metadata of an existing index without rebuilding.")
    p_idx.add_argument("-q", "--quiet", action="store_true", help="Suppress interactive progress output.")
    p_idx.set_defaults(func=_cmd_index)

    # scan
    p_scan = sub.add_parser("scan", help="Scan one or more files, archives, or directories for seeded PRNG sequences.")
    p_scan.add_argument("targets", nargs="+", help="One or more files, .zip/.tar.gz archives, or directories.")
    p_scan.add_argument("--index-dir", default=None, help="Custom index directory.")
    p_scan.add_argument("--preset", choices=tuple(PRESET_CONFIGS), default=None, help="Index preset if auto-building on first run (default: standard).")
    p_scan.add_argument("--auto-build", action="store_true", help="Auto-build index if missing (enabled by default).")
    p_scan.add_argument("--no-auto-build", action="store_true", help="Fail instead of auto-building when index is missing.")
    p_scan.add_argument("--auto-preset", choices=tuple(PRESET_CONFIGS), default="standard", help="Preset used when auto-building missing index.")
    p_scan.add_argument("--min-bits", type=float, default=10.0, help="Minimum net bits of evidence (default: 10.0).")
    p_scan.add_argument("--radius", type=int, default=2, help="Quantized fingerprint neighborhood radius (0..12).")
    p_scan.add_argument("--no-auto-threshold", action="store_true", help="Disable batch multiple-testing penalty scaling.")
    p_scan.add_argument("--no-rounded", action="store_true", help="Disable correlation scan for rounded numbers.")
    p_scan.add_argument("--no-trend", action="store_true", help="Disable trend and smooth-curve residual scan.")
    p_scan.add_argument("--no-order-free", action="store_true", help="Disable order-free sorted quantile scan.")
    p_scan.add_argument("--show-subthreshold", action="store_true", help="Also list sub-threshold candidates.")
    p_scan.add_argument("-w", "--workers", type=int, default=1, help="Worker processes for parallel extraction and shared-mmap scanning (0 = all CPU cores, default: 1).")
    p_scan.add_argument("--out-dir", default=None, help="Write full audit bundle (report.md, report.json, hits.csv, replays/) to directory.")
    p_scan.add_argument("--out-json", default=None, help="Write full scan report to JSON file.")
    p_scan.add_argument("--out-csv", default=None, help="Write summary table of hits to CSV file.")
    p_scan.add_argument("-q", "--quiet", action="store_true", help="Suppress interactive progress and tips.")
    p_scan.set_defaults(func=_cmd_scan)

    # report
    p_rep = sub.add_parser("report", help="Filter and summarize a saved JSON scan report.")
    p_rep.add_argument("scan_json", nargs="?", default=None, help="Path to JSON file (omit to use most recent scan).")
    p_rep.add_argument("--index-dir", default=None, help="Custom index directory when loading cached last scan.")
    p_rep.add_argument("--min-bits", type=float, default=None, help="Filter hits by minimum net bits.")
    p_rep.add_argument("--engine", default=None, help="Filter hits by PRNG engine name.")
    p_rep.add_argument("--tier", choices=("high", "medium", "low"), default=None, help="Filter hits by confidence tier.")
    p_rep.add_argument("--show-subthreshold", action="store_true", help="Display sub-threshold candidates.")
    p_rep.add_argument("--out-csv", default=None, help="Export filtered hits to CSV.")
    p_rep.set_defaults(func=_cmd_report)

    # replay
    p_rpl = sub.add_parser("replay", help="Verify a hit draw-by-draw and emit a standalone reproduction script.")
    p_rpl.add_argument("scan_json", nargs="?", default=None, help="Path to JSON scan report (omit to replay most recent scan).")
    p_rpl.add_argument("--index-dir", default=None, help="Custom index directory when replaying cached last scan.")
    p_rpl.add_argument("--hit", type=int, default=0, help="0-based hit index from the report (default: 0).")
    p_rpl.add_argument("--max-rows", type=int, default=25, help="Maximum table rows to print.")
    p_rpl.add_argument("--out", default=None, help="Write standalone reproduction script to this path.")
    p_rpl.add_argument("--lang", choices=("python", "r", "matlab"), default="python", help="Language for --out script.")
    p_rpl.set_defaults(func=_cmd_replay)

    # demo
    p_demo = sub.add_parser("demo", help="Generate synthetic CSV, Excel, SVG, and PDF test files.")
    p_demo.add_argument("out_dir", help="Directory where demo files will be written.")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
