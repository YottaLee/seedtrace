"""SVG vector figure extractor supporting nested CTM transforms, <use> marker stamps, shapes, and paths."""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import re

from lxml import etree
import numpy as np

from seedtrace.models import ExtractedSeries

Affine2D = tuple[float, float, float, float, float, float]  # (a, b, c, d, e, f)
IDENTITY_AFFINE: Affine2D = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)

_TRANSFORM_CALL_RE = re.compile(r"([a-zA-Z]+)\s*\(([^)]*)\)")
_NUM_TOKEN_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_PATH_TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def _mul_affine(m1: Affine2D, m2: Affine2D) -> Affine2D:
    """Multiply 2D SVG affine matrices m1 @ m2 where [x', y', 1]^T = M @ [x, y, 1]^T."""
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _apply_affine(m: Affine2D, x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = m
    return a * x + c * y + e, b * x + d * y + f


def parse_svg_transform(attr: str | None) -> Affine2D:
    if not attr:
        return IDENTITY_AFFINE
    cur = IDENTITY_AFFINE
    for name, args_str in _TRANSFORM_CALL_RE.findall(attr):
        nums = [float(t) for t in _NUM_TOKEN_RE.findall(args_str)]
        op = name.lower()
        sub = IDENTITY_AFFINE
        if op == "matrix" and len(nums) >= 6:
            sub = (nums[0], nums[1], nums[2], nums[3], nums[4], nums[5])
        elif op == "translate" and len(nums) >= 1:
            tx = nums[0]
            ty = nums[1] if len(nums) >= 2 else 0.0
            sub = (1.0, 0.0, 0.0, 1.0, tx, ty)
        elif op == "scale" and len(nums) >= 1:
            sx = nums[0]
            sy = nums[1] if len(nums) >= 2 else sx
            sub = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        elif op == "rotate" and len(nums) >= 1:
            rad = math.radians(nums[0])
            cs, sn = math.cos(rad), math.sin(rad)
            rot = (cs, sn, -sn, cs, 0.0, 0.0)
            if len(nums) >= 3:
                cx, cy = nums[1], nums[2]
                sub = _mul_affine(
                    (1.0, 0.0, 0.0, 1.0, cx, cy),
                    _mul_affine(rot, (1.0, 0.0, 0.0, 1.0, -cx, -cy)),
                )
            else:
                sub = rot
        cur = _mul_affine(cur, sub)
    return cur


def parse_svg_path_vertices(d_attr: str) -> tuple[list[tuple[float, float]], bool]:
    """Extract anchor vertices from an SVG path `d` attribute and whether it closes."""
    tokens = _PATH_TOKEN_RE.findall(d_attr)
    pts: list[tuple[float, float]] = []
    closed = False
    i = 0
    n = len(tokens)
    cmd = ""
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0

    def _is_cmd(tok: str) -> bool:
        return len(tok) == 1 and tok.isalpha()

    while i < n:
        if _is_cmd(tokens[i]):
            cmd = tokens[i]
            i += 1
            if cmd in ("Z", "z"):
                closed = True
                cx, cy = sx, sy
                continue
        if not cmd:
            break

        try:
            if cmd in ("M", "m"):
                dx, dy = float(tokens[i]), float(tokens[i + 1])
                i += 2
                cx = dx if cmd == "M" else cx + dx
                cy = dy if cmd == "M" else cy + dy
                sx, sy = cx, cy
                pts.append((cx, cy))
                cmd = "L" if cmd == "M" else "l"
            elif cmd in ("L", "l"):
                dx, dy = float(tokens[i]), float(tokens[i + 1])
                i += 2
                cx = dx if cmd == "L" else cx + dx
                cy = dy if cmd == "L" else cy + dy
                pts.append((cx, cy))
            elif cmd in ("H", "h"):
                dx = float(tokens[i])
                i += 1
                cx = dx if cmd == "H" else cx + dx
                pts.append((cx, cy))
            elif cmd in ("V", "v"):
                dy = float(tokens[i])
                i += 1
                cy = dy if cmd == "V" else cy + dy
                pts.append((cx, cy))
            elif cmd in ("C", "c"):
                dx, dy = float(tokens[i + 4]), float(tokens[i + 5])
                i += 6
                cx = dx if cmd == "C" else cx + dx
                cy = dy if cmd == "C" else cy + dy
                pts.append((cx, cy))
            elif cmd in ("S", "s", "Q", "q"):
                dx, dy = float(tokens[i + 2]), float(tokens[i + 3])
                i += 4
                cx = dx if cmd.isupper() else cx + dx
                cy = dy if cmd.isupper() else cy + dy
                pts.append((cx, cy))
            elif cmd in ("T", "t"):
                dx, dy = float(tokens[i]), float(tokens[i + 1])
                i += 2
                cx = dx if cmd == "T" else cx + dx
                cy = dy if cmd == "T" else cy + dy
                pts.append((cx, cy))
            elif cmd in ("A", "a"):
                dx, dy = float(tokens[i + 5]), float(tokens[i + 6])
                i += 7
                cx = dx if cmd == "A" else cx + dx
                cy = dy if cmd == "A" else cy + dy
                pts.append((cx, cy))
            else:
                i += 1
        except (IndexError, ValueError):
            break

    return pts, closed


def _style_signature(elem: etree._Element) -> str:
    style = elem.get("style", "")
    fill = elem.get("fill", "")
    stroke = elem.get("stroke", "")
    cls = elem.get("class", "")
    return f"{cls}|{fill}|{stroke}|{style}"


def extract_svg_file(path: Path, min_len: int = 6) -> list[ExtractedSeries]:
    """Extract scatter marker families and polyline/path curves from an SVG vector plot."""
    parser = etree.XMLParser(recover=True, resolve_entities=False, huge_tree=True)
    root = etree.fromstring(path.read_bytes(), parser=parser)

    marker_clusters: dict[str, list[tuple[float, float]]] = defaultdict(list)
    curves: list[tuple[str, list[tuple[float, float]]]] = []

    def _walk(node: etree._Element, parent_ctm: Affine2D, group_label: str) -> None:
        if not isinstance(node.tag, str):
            return
        local_tag = etree.QName(node).localname.lower()
        if local_tag in {"defs", "clippath", "mask", "metadata", "style", "text", "tspan"}:
            return

        ctm = _mul_affine(parent_ctm, parse_svg_transform(node.get("transform")))
        node_id = node.get("id")
        cur_group = node_id if (local_tag == "g" and node_id) else group_label

        if local_tag == "use":
            href = (
                node.get("href")
                or node.get("{http://www.w3.org/1999/xlink}href")
                or "use"
            )
            x = float(node.get("x", "0") or 0.0)
            y = float(node.get("y", "0") or 0.0)
            px, py = _apply_affine(ctm, x, y)
            sig = f"use:{cur_group}:{href}:{_style_signature(node)}"
            marker_clusters[sig].append((px, py))

        elif local_tag in {"circle", "ellipse"}:
            cx = float(node.get("cx", "0") or 0.0)
            cy = float(node.get("cy", "0") or 0.0)
            r = node.get("r") or f"{node.get('rx', '0')}x{node.get('ry', '0')}"
            px, py = _apply_affine(ctm, cx, cy)
            sig = f"{local_tag}:{cur_group}:r={r}:{_style_signature(node)}"
            marker_clusters[sig].append((px, py))

        elif local_tag == "rect":
            try:
                x = float(node.get("x", "0") or 0.0)
                y = float(node.get("y", "0") or 0.0)
                w = float(node.get("width", "0") or 0.0)
                h = float(node.get("height", "0") or 0.0)
            except ValueError:
                w, h = 0.0, 0.0
                x, y = 0.0, 0.0
            if 0.0 < w <= 24.0 and 0.0 < h <= 24.0:
                px, py = _apply_affine(ctm, x + 0.5 * w, y + 0.5 * h)
                sig = f"rect:{cur_group}:{round(w,1)}x{round(h,1)}:{_style_signature(node)}"
                marker_clusters[sig].append((px, py))

        elif local_tag in {"polyline", "polygon"}:
            nums = [float(t) for t in _NUM_TOKEN_RE.findall(node.get("points", ""))]
            pts = [_apply_affine(ctm, nums[k], nums[k + 1]) for k in range(0, len(nums) - 1, 2)]
            if len(pts) >= min_len:
                curves.append((f"{local_tag}:{node_id or cur_group}", pts))

        elif local_tag == "path":
            d_attr = node.get("d", "")
            if d_attr:
                raw_pts, closed = parse_svg_path_vertices(d_attr)
                pts = [_apply_affine(ctm, px, py) for px, py in raw_pts]
                if len(pts) >= 2:
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    bw = max(xs) - min(xs)
                    bh = max(ys) - min(ys)
                    # Small closed glyph -> scatter marker; wider open path -> curve
                    if (closed or len(pts) <= 16) and bw <= 24.0 and bh <= 24.0 and (bw + bh) > 0.1:
                        cx = float(np.mean(xs))
                        cy = float(np.mean(ys))
                        sig = (
                            f"path_marker:{cur_group}:{round(bw,1)}x{round(bh,1)}:"
                            f"{_style_signature(node)}"
                        )
                        marker_clusters[sig].append((cx, cy))
                    elif len(pts) >= min_len:
                        curves.append((f"path:{node_id or cur_group}", pts))

        for child in node:
            _walk(child, ctm, cur_group)

    _walk(root, IDENTITY_AFFINE, "root")

    out: list[ExtractedSeries] = []
    src = str(path)

    for c_idx, (sig, pts) in enumerate(marker_clusters.items()):
        if len(pts) < min_len:
            continue
        arr_x = np.asarray([p[0] for p in pts], dtype=np.float64)
        arr_y = np.asarray([p[1] for p in pts], dtype=np.float64)
        short_label = sig.split(":")[0] + f"#{c_idx}"
        gkey = f"svg_cluster_{c_idx}"
        loc_x = f"svg cluster={c_idx} ({short_label}, n={len(pts)}) axis=x"
        loc_y = f"svg cluster={c_idx} ({short_label}, n={len(pts)}) axis=y"
        out.append(
            ExtractedSeries(
                series_id=f"{path.name}:c{c_idx}:x",
                source_path=src,
                format_type="svg",
                kind="scatter_x",
                locator=loc_x,
                values=arr_x,
                paired_values=arr_y,
                paired_locator=loc_y,
                group_key=gkey,
            )
        )
        out.append(
            ExtractedSeries(
                series_id=f"{path.name}:c{c_idx}:y",
                source_path=src,
                format_type="svg",
                kind="scatter_y",
                locator=loc_y,
                values=arr_y,
                paired_values=arr_x,
                paired_locator=loc_x,
                group_key=gkey,
            )
        )

    for p_idx, (label, pts) in enumerate(curves):
        if len(pts) < min_len:
            continue
        arr_x = np.asarray([p[0] for p in pts], dtype=np.float64)
        arr_y = np.asarray([p[1] for p in pts], dtype=np.float64)
        gkey = f"svg_curve_{p_idx}"
        loc_x = f"svg curve={p_idx} ({label}, n={len(pts)}) axis=x"
        loc_y = f"svg curve={p_idx} ({label}, n={len(pts)}) axis=y"
        out.append(
            ExtractedSeries(
                series_id=f"{path.name}:p{p_idx}:x",
                source_path=src,
                format_type="svg",
                kind="curve_x",
                locator=loc_x,
                values=arr_x,
                paired_values=arr_y,
                paired_locator=loc_y,
                group_key=gkey,
            )
        )
        out.append(
            ExtractedSeries(
                series_id=f"{path.name}:p{p_idx}:y",
                source_path=src,
                format_type="svg",
                kind="curve_y",
                locator=loc_y,
                values=arr_y,
                paired_values=arr_x,
                paired_locator=loc_x,
                group_key=gkey,
            )
        )

    return out
