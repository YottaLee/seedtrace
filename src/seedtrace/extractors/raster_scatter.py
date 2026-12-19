"""Color-decomposed raster scatter plot marker extractor (.png, .jpg, .jpeg, .webp, .bmp, .tif)."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_opening,
    find_objects,
    gaussian_filter,
    grey_opening,
    label,
    maximum_filter,
)

from seedtrace.models import ExtractedSeries


def _strip_structural_lines(ink: np.ndarray, line_len: int) -> np.ndarray:
    """Suppress horizontal and vertical axes, borders, and solid grid lines via 1D morphological opening."""
    horiz = grey_opening(ink, size=(1, line_len))
    vert = grey_opening(ink, size=(line_len, 1))
    cleaned = ink - np.maximum(horiz, vert)
    return np.maximum(cleaned, 0.0)


def _filter_text_like_components(mask: np.ndarray, img_h: int, img_w: int) -> np.ndarray:
    """Reject marginal axis tick labels and horizontal text-baseline glyph runs without external OCR."""
    labeled, n_comp = label(mask)
    if n_comp == 0:
        return mask

    slices = find_objects(labeled)
    # Collect bounding-box stats: (comp_id, y0, y1, x0, x1, h, w)
    char_candidates: list[tuple[int, int, int, int, int]] = []
    drop_ids: set[int] = set()

    margin_y = int(0.035 * img_h)
    margin_x = int(0.035 * img_w)

    for cid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sy, sx = sl
        y0, y1 = sy.start, sy.stop
        x0, x1 = sx.start, sx.stop
        bh = y1 - y0
        bw = x1 - x0

        # Huge blobs or single-pixel JPEG dust are never scatter markers
        if (bh > 0.18 * img_h and bw > 0.18 * img_w) or (bh <= 1 and bw <= 1):
            drop_ids.add(cid)
            continue

        # Outer frame margin artifacts
        if y1 <= margin_y or y0 >= img_h - margin_y or x1 <= margin_x or x0 >= img_w - margin_x:
            drop_ids.add(cid)
            continue

        # Character-sized glyphs for horizontal text-line detection
        if 5 <= bh <= max(36, int(0.045 * img_h)) and 2 <= bw <= max(32, int(0.04 * img_w)):
            char_candidates.append((cid, y0, y1, x0, x1))

    # Detect horizontal text baselines: >= 4 character-sized glyphs sharing top/bottom baseline & tight x-gap
    if len(char_candidates) >= 4:
        char_candidates.sort(key=lambda t: (t[2], t[3]))  # sort by baseline y1, then x0
        n_c = len(char_candidates)
        visited = [False] * n_c
        for i in range(n_c):
            if visited[i]:
                continue
            cid_i, y0_i, y1_i, x0_i, x1_i = char_candidates[i]
            h_i = y1_i - y0_i
            line_group = [i]
            last_x1 = x1_i
            # Scan nearby baseline candidates
            same_band = [
                j
                for j in range(n_c)
                if abs(char_candidates[j][2] - y1_i) <= 3
                and abs((char_candidates[j][2] - char_candidates[j][1]) - h_i) <= 5
            ]
            same_band.sort(key=lambda j: char_candidates[j][3])
            run: list[int] = []
            prev_right = -9999
            for j in same_band:
                _, _, _, lx0, lx1 = char_candidates[j]
                if not run or (0 <= lx0 - prev_right <= max(14, int(1.3 * h_i))):
                    run.append(j)
                    prev_right = max(prev_right, lx1)
                else:
                    if len(run) >= 4:
                        for r_idx in run:
                            visited[r_idx] = True
                            drop_ids.add(char_candidates[r_idx][0])
                    run = [j]
                    prev_right = lx1
            if len(run) >= 4:
                for r_idx in run:
                    visited[r_idx] = True
                    drop_ids.add(char_candidates[r_idx][0])
            _ = line_group, last_x1, cid_i

    if not drop_ids:
        return mask
    keep_lut = np.ones(n_comp + 1, dtype=bool)
    keep_lut[0] = False
    for did in drop_ids:
        keep_lut[did] = False
    return keep_lut[labeled]


def _extract_layer_peaks(
    intensity: np.ndarray,
    active_mask: np.ndarray,
) -> list[tuple[float, float]]:
    """Find sub-pixel 2D marker centers (handles both filled dots and overlapping 'x'/'+' crosses)."""
    if not np.any(active_mask):
        return []

    img_h, img_w = intensity.shape
    cleaned_mask = _filter_text_like_components(active_mask, img_h, img_w)
    if not np.any(cleaned_mask):
        return []

    # Estimate characteristic marker scale from isolated connected components
    labeled, n_comp = label(cleaned_mask)
    if n_comp < 6:
        return []
    slices = find_objects(labeled)
    diams: list[float] = []
    for sl in slices:
        if sl is None:
            continue
        bh = sl[0].stop - sl[0].start
        bw = sl[1].stop - sl[1].start
        if 2 <= bh <= 80 and 2 <= bw <= 80:
            diams.append(0.5 * (bh + bw))
    if not diams:
        return []

    # Use 35th percentile of component sizes to capture isolated single-marker scale rather than merged clusters
    single_diam = float(np.percentile(diams, 35))
    sigma = max(1.1, min(4.5, 0.20 * single_diam))
    nms_size = max(5, min(15, int(round(0.45 * single_diam)) | 1))

    field = np.where(cleaned_mask, intensity, 0.0).astype(np.float32)
    smooth = gaussian_filter(field, sigma=sigma)

    positive_vals = smooth[cleaned_mask]
    if positive_vals.size == 0:
        return []
    peak_thresh = max(float(np.percentile(positive_vals, 25)) * 0.55, float(np.max(positive_vals)) * 0.10)

    local_max = (smooth == maximum_filter(smooth, size=nms_size)) & (smooth >= peak_thresh)
    py_arr, px_arr = np.nonzero(local_max)
    if py_arr.shape[0] < 10 or py_arr.shape[0] > 5000:
        return []

    # Sub-pixel intensity-weighted centroid refinement in a local window around each peak
    rad = max(2, min(6, int(round(sigma * 1.4))))
    coords: list[tuple[float, float]] = []
    grid_offsets = np.arange(-rad, rad + 1, dtype=np.float64)
    gy_off, gx_off = np.meshgrid(grid_offsets, grid_offsets, indexing="ij")

    for py, px in zip(py_arr.tolist(), px_arr.tolist()):
        if py - rad < 0 or py + rad + 1 > img_h or px - rad < 0 or px + rad + 1 > img_w:
            coords.append((float(px), float(py)))
            continue
        patch = smooth[py - rad : py + rad + 1, px - rad : px + rad + 1].astype(np.float64)
        p_min = float(np.min(patch))
        weights = np.maximum(patch - p_min, 0.0)
        w_sum = float(np.sum(weights))
        if w_sum > 1e-9:
            dy = float(np.sum(weights * gy_off)) / w_sum
            dx = float(np.sum(weights * gx_off)) / w_sum
            coords.append((px + dx, py + dy))
        else:
            coords.append((float(px), float(py)))

    return coords


def _to_opaque_rgb(pil_img: Image.Image) -> Image.Image:
    """Alpha-composite RGBA/LA/palette images onto a white canvas instead of black zero-alpha pixels."""
    if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
        rgba = pil_img.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white, rgba).convert("RGB")
    return pil_img.convert("RGB")


def _detect_closed_subplot_boxes(arr_rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect interior `[y0, y1, x0, x1]` boxes of both 4-sided frames and 2-sided L-shaped open subplot axes."""
    img_h, img_w, _ = arr_rgb.shape
    if img_h < 350 or img_w < 350:
        return []

    c_max = np.max(arr_rgb, axis=2)
    c_min = np.min(arr_rgb, axis=2)
    dark_achrom = ((c_max - c_min) < 35.0) & (c_max < 175.0)
    min_spine = max(95, int(round(0.055 * min(img_h, img_w))))
    horiz = binary_opening(dark_achrom, structure=np.ones((1, min_spine), dtype=bool))
    vert = binary_opening(dark_achrom, structure=np.ones((min_spine, 1), dtype=bool))

    # Every 2-sided L-axis AND 4-sided frame has a bottom-left origin where a Y-spine goes UP and an X-spine goes RIGHT
    intersections = binary_dilation(horiz, iterations=3) & binary_dilation(vert, iterations=3)
    inter_lbl, n_inter = label(intersections)
    if n_inter == 0:
        return []

    raw_boxes: list[tuple[int, int, int, int]] = []
    for sl in find_objects(inter_lbl):
        if sl is None:
            continue
        yc = (sl[0].start + sl[0].stop) // 2
        xc = (sl[1].start + sl[1].stop) // 2

        # Trace upward along vertical spine from yc
        col_band = np.any(vert[: min(img_h, yc + 4), max(0, xc - 4) : min(img_w, xc + 5)], axis=1)
        y_top = yc
        gap = 0
        for y in range(yc, -1, -1):
            if col_band[y]:
                y_top = y
                gap = 0
            else:
                gap += 1
                if gap > 6:
                    break

        # Trace rightward along horizontal spine from xc
        row_band = np.any(horiz[max(0, yc - 4) : min(img_h, yc + 5), max(0, xc - 3) :], axis=0)
        x_off = 0
        gap = 0
        for dx in range(row_band.shape[0]):
            if row_band[dx]:
                x_off = dx
                gap = 0
            else:
                gap += 1
                if gap > 6:
                    break
        x_right = max(0, xc - 3) + x_off

        bh = yc - y_top
        bw = x_right - xc
        if (
            bh >= 110
            and bw >= 110
            and (bh * bw) >= 20000
            and not (bh > 0.92 * img_h and bw > 0.92 * img_w)
        ):
            raw_boxes.append((y_top + 3, yc - 3, xc + 3, x_right - 3))

    # Deduplicate overlapping boxes (IoU > 0.5)
    raw_boxes.sort(key=lambda b: -((b[1] - b[0]) * (b[3] - b[2])))
    kept: list[tuple[int, int, int, int]] = []
    for cand in raw_boxes:
        cy0, cy1, cx0, cx1 = cand
        c_area = float((cy1 - cy0) * (cx1 - cx0))
        dup = False
        for py0, py1, px0, px1 in kept:
            iy = max(0, min(cy1, py1) - max(cy0, py0))
            ix = max(0, min(cx1, px1) - max(cx0, px0))
            inter = float(iy * ix)
            p_area = float((py1 - py0) * (px1 - px0))
            if inter / max(1.0, min(c_area, p_area)) > 0.55:
                dup = True
                break
        if not dup:
            kept.append(cand)

    kept.sort(key=lambda b: (b[0] // 80, b[2]))
    return kept


def _extract_single_region(
    arr: np.ndarray,
    source_path: str,
    image_label: str,
    min_points: int = 14,
) -> list[ExtractedSeries]:
    img_h, img_w, _ = arr.shape
    if img_h < 60 or img_w < 60:
        return []

    border_pixels = np.concatenate(
        [
            arr[:3, :, :].reshape(-1, 3),
            arr[-3:, :, :].reshape(-1, 3),
            arr[:, :3, :].reshape(-1, 3),
            arr[:, -3:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg = np.median(border_pixels, axis=0)
    # Default to white background if crop border sits on dark photograph content
    if float(np.mean(bg)) < 160.0:
        p85_rgb = np.percentile(arr.reshape(-1, 3), 85, axis=0)
        if float(np.mean(p85_rgb)) > 210.0:
            bg = p85_rgb
        else:
            # Dark photograph / SEM / electroluminescence panel -> not a white-canvas scatter plot
            return []

    diff = arr - bg[None, None, :]
    ink_dist = np.linalg.norm(diff, axis=2)

    line_kernel = max(20, int(round(0.04 * min(img_h, img_w))))
    clean_ink = _strip_structural_lines(ink_dist, line_len=line_kernel)

    c_max = np.max(arr, axis=2)
    c_min = np.min(arr, axis=2)
    chroma = c_max - c_min

    out: list[ExtractedSeries] = []
    fname = Path(source_path).name

    chrom_mask = (chroma >= 26.0) & (clean_ink >= 24.0)
    # Guard against continuous heatmaps/photos where >35% of the entire box is solid chromatic fill
    if 40 <= int(np.sum(chrom_mask)) <= int(0.35 * img_h * img_w):
        r_ch = arr[:, :, 0]
        g_ch = arr[:, :, 1]
        b_ch = arr[:, :, 2]
        hue = np.mod(
            np.arctan2(math.sqrt(3.0) * (g_ch - b_ch), 2.0 * r_ch - g_ch - b_ch),
            2.0 * math.pi,
        )
        n_bins = 36
        bin_width = (2.0 * math.pi) / n_bins
        hist, _ = np.histogram(
            hue[chrom_mask], bins=n_bins, range=(0.0, 2.0 * math.pi), weights=chroma[chrom_mask]
        )

        padded = np.concatenate([[hist[-1]], hist, [hist[0]]])
        smooth_hist = 0.25 * padded[:-2] + 0.50 * padded[1:-1] + 0.25 * padded[2:]
        total_w = float(np.sum(hist))
        peak_bins: list[int] = []
        for b_idx in range(n_bins):
            prev_v = smooth_hist[(b_idx - 1) % n_bins]
            next_v = smooth_hist[(b_idx + 1) % n_bins]
            cur_v = smooth_hist[b_idx]
            if cur_v >= prev_v and cur_v > next_v and cur_v >= 0.04 * total_w:
                peak_bins.append(b_idx)

        peak_bins.sort(key=lambda b_idx: -float(smooth_hist[b_idx]))
        chosen_peaks: list[float] = []
        for b_idx in peak_bins:
            center_ang = (b_idx + 0.5) * bin_width
            if all(
                abs(((center_ang - p_ang + math.pi) % (2.0 * math.pi)) - math.pi) >= 0.52
                for p_ang in chosen_peaks
            ):
                chosen_peaks.append(center_ang)
            if len(chosen_peaks) >= 6:
                break

        for h_idx, p_ang in enumerate(chosen_peaks):
            ang_diff = np.abs(np.mod(hue - p_ang + math.pi, 2.0 * math.pi) - math.pi)
            layer_mask = chrom_mask & (ang_diff <= 0.48)
            pts = _extract_layer_peaks(chroma * 0.6 + clean_ink * 0.4, layer_mask)
            if min_points <= len(pts) <= 1500:
                xs = np.asarray([p[0] for p in pts], dtype=np.float64)
                ys = np.asarray([p[1] for p in pts], dtype=np.float64)
                deg = int(round(math.degrees(p_ang))) % 360
                loc = f"{image_label} hue={deg}deg (n={len(pts)})"
                out.append(
                    ExtractedSeries(
                        series_id=f"{fname}:{image_label}:hue{deg}",
                        source_path=source_path,
                        format_type="raster",
                        kind="raster_cloud_2d",
                        locator=loc,
                        values=xs,
                        paired_values=ys,
                        paired_locator=f"{loc} axis=y",
                        group_key=f"{image_label}:hue{deg}",
                        metadata={"layer_index": h_idx, "hue_deg": deg},
                    )
                )

    achrom_candidates = clean_ink[chroma < 26.0]
    if achrom_candidates.size > 100:
        p995 = float(np.percentile(achrom_candidates, 99.5))
        if p995 >= 55.0:
            dark_thresh = max(48.0, 0.52 * p995)
            dark_mask = (chroma < 26.0) & (clean_ink >= dark_thresh)
            if int(np.sum(dark_mask)) <= int(0.25 * img_h * img_w):
                pts_dark = _extract_layer_peaks(clean_ink, dark_mask)
                max_dark = 450 if out else 1500
                if min_points <= len(pts_dark) <= max_dark:
                    xs = np.asarray([p[0] for p in pts_dark], dtype=np.float64)
                    ys = np.asarray([p[1] for p in pts_dark], dtype=np.float64)
                    loc = f"{image_label} dark_layer (n={len(pts_dark)})"
                    out.append(
                        ExtractedSeries(
                            series_id=f"{fname}:{image_label}:dark",
                            source_path=source_path,
                            format_type="raster",
                            kind="raster_cloud_2d",
                            locator=loc,
                            values=xs,
                            paired_values=ys,
                            paired_locator=f"{loc} axis=y",
                            group_key=f"{image_label}:dark",
                        )
                    )

    return out


def extract_raster_image_obj(
    pil_img: Image.Image,
    source_path: str,
    image_label: str = "raster",
    min_points: int = 14,
) -> list[ExtractedSeries]:
    """Decompose a single-panel or multi-panel raster figure into per-panel hue/achromatic 2D clouds."""
    rgb_img = _to_opaque_rgb(pil_img)
    orig_w, orig_h = rgb_img.size
    if orig_w < 80 or orig_h < 80:
        return []

    max_dim = max(orig_w, orig_h)
    if max_dim > 2200:
        scale = 2200.0 / max_dim
        rgb_img = rgb_img.resize(
            (max(80, int(round(orig_w * scale))), max(80, int(round(orig_h * scale)))),
            Image.Resampling.BILINEAR,
        )

    arr = np.asarray(rgb_img, dtype=np.float32)
    boxes = _detect_closed_subplot_boxes(arr)
    if len(boxes) >= 2:
        results: list[ExtractedSeries] = []
        for p_idx, (y0, y1, x0, x1) in enumerate(boxes):
            sub_arr = arr[y0:y1, x0:x1, :]
            results.extend(
                _extract_single_region(
                    sub_arr,
                    source_path=source_path,
                    image_label=f"{image_label} panel={p_idx}[{x0}:{x1},{y0}:{y1}]",
                    min_points=min_points,
                )
            )
        if results:
            return results

    return _extract_single_region(arr, source_path=source_path, image_label=image_label, min_points=min_points)


def extract_raster_file(path: Path, min_points: int = 14) -> list[ExtractedSeries]:
    """Extract 2D marker clouds from a standalone raster image (.png, .jpg, .webp, .bmp, .tif)."""
    with Image.open(path) as img:
        return extract_raster_image_obj(img, str(path), image_label="image0", min_points=min_points)


def extract_raster_from_bytes(
    raw_bytes: bytes | BinaryIO,
    source_path: str,
    image_label: str,
    min_points: int = 14,
) -> list[ExtractedSeries]:
    buf = io.BytesIO(raw_bytes) if isinstance(raw_bytes, bytes) else raw_bytes
    with Image.open(buf) as img:
        return extract_raster_image_obj(img, source_path, image_label=image_label, min_points=min_points)
