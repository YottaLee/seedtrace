"""Color-decomposed raster scatter plot marker extractor (.png, .jpg, .jpeg, .webp, .bmp, .tif)."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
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

    # Detect horizontal text baselines in O(N log N) via binary search over baseline-sorted glyphs
    if len(char_candidates) >= 4:
        char_candidates.sort(key=lambda t: (t[2], t[3]))  # sort by baseline y1, then x0
        y1_keys = [t[2] for t in char_candidates]
        n_c = len(char_candidates)
        visited = [False] * n_c
        for i in range(n_c):
            if visited[i]:
                continue
            _, y0_i, y1_i, _, _ = char_candidates[i]
            h_i = y1_i - y0_i
            lo = bisect_left(y1_keys, y1_i - 3)
            hi = bisect_right(y1_keys, y1_i + 3)
            same_band = [
                j
                for j in range(lo, hi)
                if abs((char_candidates[j][2] - char_candidates[j][1]) - h_i) <= 5
            ]
            if len(same_band) < 4:
                continue
            same_band.sort(key=lambda j: char_candidates[j][3])
            run: list[int] = []
            prev_right = -9999
            max_xgap = max(14, int(1.3 * h_i))
            for j in same_band:
                _, _, _, lx0, lx1 = char_candidates[j]
                if not run or (0 <= lx0 - prev_right <= max_xgap):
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
    min_y, min_x = img_h, img_w
    max_y, max_x = 0, 0
    for sl in slices:
        if sl is None:
            continue
        sy, sx = sl
        if sy.start < min_y:
            min_y = sy.start
        if sy.stop > max_y:
            max_y = sy.stop
        if sx.start < min_x:
            min_x = sx.start
        if sx.stop > max_x:
            max_x = sx.stop
        bh = sy.stop - sy.start
        bw = sx.stop - sx.start
        if 2 <= bh <= 80 and 2 <= bw <= 80:
            diams.append(0.5 * (bh + bw))
    if not diams or max_y <= min_y or max_x <= min_x:
        return []

    # Use 35th percentile of component sizes to capture isolated single-marker scale rather than merged clusters
    single_diam = float(np.percentile(diams, 35))
    sigma = max(1.1, min(4.5, 0.20 * single_diam))
    nms_size = max(5, min(15, int(round(0.45 * single_diam)) | 1))

    pad = max(8, int(math.ceil(sigma * 3.0)) + 2)
    cy0 = max(0, min_y - pad)
    cy1 = min(img_h, max_y + pad)
    cx0 = max(0, min_x - pad)
    cx1 = min(img_w, max_x + pad)
    sub_mask = cleaned_mask[cy0:cy1, cx0:cx1]
    sub_int = intensity[cy0:cy1, cx0:cx1]

    field = np.where(sub_mask, sub_int, np.float32(0.0))
    smooth = gaussian_filter(field, sigma=sigma)

    positive_vals = smooth[sub_mask]
    if positive_vals.size == 0:
        return []
    peak_thresh = max(float(np.percentile(positive_vals, 25)) * 0.55, float(np.max(positive_vals)) * 0.10)

    local_max = (smooth == maximum_filter(smooth, size=nms_size)) & (smooth >= peak_thresh)
    py_arr, px_arr = np.nonzero(local_max)
    if py_arr.shape[0] < 10 or py_arr.shape[0] > 5000:
        return []

    # Sub-pixel intensity-weighted centroid refinement in a local window around each peak
    sub_h, sub_w = smooth.shape
    rad = max(2, min(6, int(round(sigma * 1.4))))
    coords: list[tuple[float, float]] = []
    grid_offsets = np.arange(-rad, rad + 1, dtype=np.float64)
    gy_off, gx_off = np.meshgrid(grid_offsets, grid_offsets, indexing="ij")

    for py, px in zip(py_arr.tolist(), px_arr.tolist()):
        if py - rad < 0 or py + rad + 1 > sub_h or px - rad < 0 or px + rad + 1 > sub_w:
            coords.append((float(cx0 + px), float(cy0 + py)))
            continue
        patch = smooth[py - rad : py + rad + 1, px - rad : px + rad + 1].astype(np.float64)
        p_min = float(np.min(patch))
        weights = np.maximum(patch - p_min, 0.0)
        w_sum = float(np.sum(weights))
        if w_sum > 1e-9:
            dy = float(np.sum(weights * gy_off)) / w_sum
            dx = float(np.sum(weights * gx_off)) / w_sum
            coords.append((cx0 + px + dx, cy0 + py + dy))
        else:
            coords.append((float(cx0 + px), float(cy0 + py)))

    return coords


def _to_opaque_rgb(pil_img: Image.Image) -> Image.Image:
    """Alpha-composite RGBA/LA/palette images onto a white canvas instead of black zero-alpha pixels."""
    if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
        rgba = pil_img.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white, rgba).convert("RGB")
    return pil_img.convert("RGB")


def _measure_light_canvas_purity(arr_rgb: np.ndarray) -> float:
    """Fast (<0.2ms) strided check for uniform light/neutral canvas background fraction.

    Scientific scatter plots sit on a uniform white, off-white, or light-gray (e.g. ggplot2/seaborn)
    canvas covering >=45% of the panel, whereas photographs, SEM/microscopy images, and continuous
    2D heatmaps lack a dominant light neutral canvas.
    """
    h, w, _ = arr_rgb.shape
    step = max(1, min(h, w) // 160)
    sub = arr_rgb[::step, ::step, :]
    if sub.dtype != np.uint8:
        sub_i16 = np.clip(sub, 0, 255).astype(np.int16)
    else:
        sub_i16 = sub.astype(np.int16)

    c_max = np.max(sub_i16, axis=2)
    c_min = np.min(sub_i16, axis=2)
    light_neutral_frac = float(np.mean((c_min >= 180) & ((c_max - c_min) <= 28)))

    q = (
        ((sub_i16[:, :, 0] >> 4) << 8)
        | ((sub_i16[:, :, 1] >> 4) << 4)
        | (sub_i16[:, :, 2] >> 4)
    )
    cnts = np.bincount(q.ravel(), minlength=4096)
    top_bin = int(np.argmax(cnts))
    med_bg = np.median(sub_i16[q == top_bin], axis=0).astype(np.int16)
    if int(np.min(med_bg)) >= 165 and int(np.max(med_bg) - np.min(med_bg)) <= 34:
        dom_light_frac = float(
            np.mean(np.max(np.abs(sub_i16 - med_bg[None, None, :]), axis=2) <= 24)
        )
    else:
        dom_light_frac = 0.0

    return max(light_neutral_frac, dom_light_frac)


def _detect_closed_subplot_boxes(arr_rgb: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect interior `[y0, y1, x0, x1]` boxes of both 4-sided frames and 2-sided L-shaped open subplot axes."""
    full_h, full_w, _ = arr_rgb.shape
    if full_h < 350 or full_w < 350:
        return []

    # Run morphological spine opening at 1/2 scale on large figures (4x fewer pixels, identical spine topology)
    ds = 2 if min(full_h, full_w) >= 700 else 1
    work = arr_rgb[::ds, ::ds, :] if ds > 1 else arr_rgb
    img_h, img_w, _ = work.shape

    c_max = np.max(work, axis=2)
    c_min = np.min(work, axis=2)
    dark_achrom = ((c_max - c_min) < 35) & (c_max < 175)
    min_spine = max(95 // ds, int(round(0.055 * min(img_h, img_w))))
    horiz = binary_opening(dark_achrom, structure=np.ones((1, min_spine), dtype=bool))
    vert = binary_opening(dark_achrom, structure=np.ones((min_spine, 1), dtype=bool))

    # Every 2-sided L-axis AND 4-sided frame has a bottom-left origin where a Y-spine goes UP and an X-spine goes RIGHT
    intersections = binary_dilation(horiz, iterations=max(2, 3 // ds)) & binary_dilation(
        vert, iterations=max(2, 3 // ds)
    )
    inter_lbl, n_inter = label(intersections)
    if n_inter == 0:
        return []

    min_box_side = 110 // ds
    min_box_area = 20000 // (ds * ds)
    max_gap = max(3, 6 // ds)
    band_pad = max(2, 4 // ds)
    inset = 3 * ds

    raw_boxes: list[tuple[int, int, int, int]] = []
    for sl in find_objects(inter_lbl):
        if sl is None:
            continue
        yc = (sl[0].start + sl[0].stop) // 2
        xc = (sl[1].start + sl[1].stop) // 2

        # Trace upward along vertical spine from yc
        col_band = np.any(
            vert[: min(img_h, yc + band_pad), max(0, xc - band_pad) : min(img_w, xc + band_pad + 1)],
            axis=1,
        )
        y_top = yc
        gap = 0
        for y in range(yc, -1, -1):
            if col_band[y]:
                y_top = y
                gap = 0
            else:
                gap += 1
                if gap > max_gap:
                    break

        # Trace rightward along horizontal spine from xc
        row_band = np.any(
            horiz[max(0, yc - band_pad) : min(img_h, yc + band_pad + 1), max(0, xc - band_pad) :],
            axis=0,
        )
        x_off = 0
        gap = 0
        for dx in range(row_band.shape[0]):
            if row_band[dx]:
                x_off = dx
                gap = 0
            else:
                gap += 1
                if gap > max_gap:
                    break
        x_right = max(0, xc - band_pad) + x_off

        bh = yc - y_top
        bw = x_right - xc
        if (
            bh >= min_box_side
            and bw >= min_box_side
            and (bh * bw) >= min_box_area
            and not (bh > 0.92 * img_h and bw > 0.92 * img_w)
        ):
            y0_f = min(full_h, y_top * ds + inset)
            y1_f = min(full_h, yc * ds - inset)
            x0_f = min(full_w, xc * ds + inset)
            x1_f = min(full_w, x_right * ds - inset)
            if y1_f - y0_f >= 90 and x1_f - x0_f >= 90:
                raw_boxes.append((y0_f, y1_f, x0_f, x1_f))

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
    arr_in: np.ndarray,
    source_path: str,
    image_label: str,
    min_points: int = 14,
) -> list[ExtractedSeries]:
    img_h, img_w, _ = arr_in.shape
    if img_h < 60 or img_w < 60:
        return []

    # Fast 0.15ms canvas background purity reject before allocating float32 or running morphology
    if _measure_light_canvas_purity(arr_in) < 0.46:
        return []

    arr = arr_in.astype(np.float32, copy=False)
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
    # Default to white background if crop border sits on dark axis spine or frame line
    if float(np.mean(bg)) < 160.0:
        step_p = max(1, min(img_h, img_w) // 160)
        p85_rgb = np.percentile(arr[::step_p, ::step_p, :].reshape(-1, 3), 85, axis=0)
        if float(np.mean(p85_rgb)) > 210.0:
            bg = p85_rgb
        else:
            return []

    diff = arr - bg[None, None, :]
    ink_dist = np.sqrt(np.sum(diff * diff, axis=2))

    line_kernel = max(20, int(round(0.04 * min(img_h, img_w))))
    clean_ink = _strip_structural_lines(ink_dist, line_len=line_kernel)

    c_max = np.max(arr, axis=2)
    c_min = np.min(arr, axis=2)
    chroma = c_max - c_min

    out: list[ExtractedSeries] = []
    fname = Path(source_path).name

    chrom_mask = (chroma >= 26.0) & (clean_ink >= 24.0)
    n_chrom = int(np.sum(chrom_mask))
    # Guard against continuous heatmaps/photos where >35% of the entire box is solid chromatic fill
    if 40 <= n_chrom <= int(0.35 * img_h * img_w):
        cy_idx, cx_idx = np.nonzero(chrom_mask)
        r_c = arr[cy_idx, cx_idx, 0]
        g_c = arr[cy_idx, cx_idx, 1]
        b_c = arr[cy_idx, cx_idx, 2]
        hue_c = np.mod(
            np.arctan2(np.float32(math.sqrt(3.0)) * (g_c - b_c), 2.0 * r_c - g_c - b_c),
            np.float32(2.0 * math.pi),
        )
        n_bins = 36
        bin_width = (2.0 * math.pi) / n_bins
        hist, _ = np.histogram(
            hue_c, bins=n_bins, range=(0.0, 2.0 * math.pi), weights=chroma[cy_idx, cx_idx]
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

        if chosen_peaks:
            comb_field = chroma * np.float32(0.6) + clean_ink * np.float32(0.4)
            layer_mask = np.zeros((img_h, img_w), dtype=bool)
            for h_idx, p_ang in enumerate(chosen_peaks):
                ang_diff = np.abs(
                    np.mod(hue_c - np.float32(p_ang - math.pi), np.float32(2.0 * math.pi))
                    - np.float32(math.pi)
                )
                sel = ang_diff <= np.float32(0.48)
                if int(np.sum(sel)) < min_points:
                    continue
                layer_mask.fill(False)
                layer_mask[cy_idx[sel], cx_idx[sel]] = True
                pts = _extract_layer_peaks(comb_field, layer_mask)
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
    native_pixels: int | None = None,
) -> list[ExtractedSeries]:
    """Decompose a single-panel or multi-panel raster figure into per-panel hue/achromatic 2D clouds."""
    orig_w, orig_h = pil_img.size
    true_pixels = native_pixels if native_pixels is not None else (orig_w * orig_h)
    if orig_w < 120 or orig_h < 120:
        return []
    if max(orig_w, orig_h) > 6.5 * min(orig_w, orig_h):
        return []

    # Fast (<0.25ms) coarse thumbnail background screen before full RGBA compositing / float32 decode
    tw = min(160, orig_w)
    th = min(160, orig_h)
    thumb_rgb = _to_opaque_rgb(pil_img.resize((tw, th), Image.Resampling.NEAREST))
    thumb_purity = _measure_light_canvas_purity(np.asarray(thumb_rgb, dtype=np.uint8))
    min_whole_purity = 0.18 if (orig_w >= 350 and orig_h >= 350) else 0.45
    if thumb_purity < min_whole_purity:
        return []

    max_dim = max(orig_w, orig_h)
    if max_dim > 1500:
        scale = 1280.0 / max_dim
        target_size = (max(120, int(round(orig_w * scale))), max(120, int(round(orig_h * scale))))
        if pil_img.mode == "P" and "transparency" not in pil_img.info:
            rgb_img = pil_img.resize(target_size, Image.Resampling.NEAREST).convert("RGB")
        elif pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
            rgb_img = _to_opaque_rgb(pil_img.resize(target_size, Image.Resampling.BILINEAR))
        else:
            rgb_img = pil_img.resize(target_size, Image.Resampling.BILINEAR).convert("RGB")
    else:
        rgb_img = _to_opaque_rgb(pil_img)

    arr_u8 = np.asarray(rgb_img, dtype=np.uint8)
    boxes = _detect_closed_subplot_boxes(arr_u8)
    img_area = arr_u8.shape[0] * arr_u8.shape[1]
    if len(boxes) >= 2 or (
        len(boxes) == 1
        and ((boxes[0][1] - boxes[0][0]) * (boxes[0][3] - boxes[0][2])) < 0.55 * img_area
    ):
        results: list[ExtractedSeries] = []
        for p_idx, (y0, y1, x0, x1) in enumerate(boxes):
            sub_arr = arr_u8[y0:y1, x0:x1, :]
            results.extend(
                _extract_single_region(
                    sub_arr,
                    source_path=source_path,
                    image_label=f"{image_label} panel={p_idx}[{x0}:{x1},{y0}:{y1}]",
                    min_points=min_points,
                )
            )
        if results or true_pixels >= 4_500_000:
            return results

    # Full-page high-DPI scans (>=4.5MP) without sub-panel plot axes are text/table/photo page composites
    if true_pixels >= 4_500_000:
        return []

    return _extract_single_region(arr_u8, source_path=source_path, image_label=image_label, min_points=min_points)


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
