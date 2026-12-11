"""Deterministic stdlib Kunling Geng / Anyscale Semantic Draw.io XML -> SVG compiler (v5).

Renders Draw.io XML (`mxfile`/`mxGraphModel`) into standalone portable SVG
with optional embedded pinned Manrope font bytes, exact OFL license metadata,
and semantic Anyscale / Kunling shapes + v5 architectural card chrome:
  1. shape=cylinder3 (3D cylinder + top ellipse cap; size=...)
  2. shape=hexagon (6-point encoder / router / pruner; size=...)
  3. shape=document (wavy S-bottom document)
  4. shape=mxgraph.flowchart.multi-document or docStack=1 (stacked docs; stackCount=2..6)
  5. chunkStack=1 (stacked rounded chunks; stackCount=2..6)
  6. shape=process (double-bar compiled prompt / pipeline step)
  7. ellipse (circle / oval terminal node)
  8. shape=cloud (smooth cubic-bezier silhouette; sampled perimeter snapping)
  9. rhombus (decision diamond; collinear side-preserving port snapping)
 10. blockArrow=down|right|up|left or shape=flexArrow (worker-pool drop arrow)
 11. v5 architectural cards (cardAccent=, cardAccentPos=, badge=, icon=, specChip=),
     zone header pills inside container <g>, canvasBorder=0, Clear-Paper #ffffff/#cbd5e1
     defaults, <=24px pill-to-path check, <=2.5px endpoint gap check, and legacy beige ban.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
from html import escape, unescape
from html.parser import HTMLParser
import math
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = REPO_ROOT / "docs" / "figures"
ASSETS_TYPOGRAPHY = REPO_ROOT / "assets" / "typography"
SVG_NS = {"svg": "http://www.w3.org/2000/svg"}

FORBIDDEN_LEAK_RE = re.compile(
    r"(?<!\d)(?:192\.168\.\d+|10\.33\.\d+|/(?:data|home|opt)/[A-Za-z0-9._-]+|(?i:[a-z]:\\(?:Users|Desktop)\\[^\s\"'<>]+)|(?<![0-9a-zA-Z])\.(?:18|141|15)(?=[:/\s\"',)\x60]|$))"
    r"|EasyConnect|elephant-goldfish|c3dgx\d*",
)
LEGACY_BEIGE_RE = re.compile(r"#(?:f2f0e9|f5f1e8|faf7f0|eee8dc|f8f7f4)\b", re.IGNORECASE)

CONTAINER_PREFIXES = ("lane", "zone", "pool", "hdr", "ftr")
CONTAINER_IDS = frozenset(("panel", "tiers", "legend", "title", "hdr_title", "hdr_sub", "ftr_legend"))
LEGACY_UNMANAGED_STEMS = frozenset(("04-evidence-to-calculation", "two-lifecycles"))

DEFAULT_STEMS = [
    "nvidia-rag-api-architecture",
    "01-rag-anyscale-architecture",
    "01c-anyscale-quickstart-e2e",
    "03-ranking-vs-threshold",
    "03d-biencoder-to-crossencoder-rerank",
    "03f-reranking-paradigms-colbert",
    "04d-ocr-table-dual-index",
    "06b-eval-online-vs-batch-ray",
    "06c-rag-triad-metrics",
    "09-structured-data-rag",
    "10a-heterogeneous-ingestion-ray",
    "10b-serving-prefix-multilevel-cache",
    "10c-ngram-speculative-and-vectordb-matrix",
]
V4_COMPACT_STEMS = frozenset(s for s in DEFAULT_STEMS if s != "nvidia-rag-api-architecture")


@dataclass(frozen=True)
class TextSpan:
    text: str
    bold: bool = False
    italic: bool = False
    code: bool = False
    color: str | None = None
    font_size: float | None = None


class _HtmlLiteParser(HTMLParser):
    """Parse safe Draw.io HTML-lite value strings into styled text lines."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.lines: list[list[TextSpan]] = [[]]
        self.bold_depth = 0
        self.italic_depth = 0
        self.code_depth = 0
        self.style_stack: list[tuple[str, str | None, float | None]] = []

    def _newline(self) -> None:
        self.lines.append([])

    def _active_color(self) -> str | None:
        for _, col, _ in reversed(self.style_stack):
            if col:
                return col
        return None

    def _active_size(self) -> float | None:
        for _, _, sz in reversed(self.style_stack):
            if sz is not None:
                return sz
        return None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = dict(attrs)
        if t in ("b", "strong"):
            self.bold_depth += 1
        elif t in ("i", "em"):
            self.italic_depth += 1
        elif t == "code":
            self.code_depth += 1
        elif t == "font":
            col = attr_map.get("color")
            raw_sz = attr_map.get("data-size")
            sz = float(raw_sz) if raw_sz and re.fullmatch(r"\d+(?:\.\d+)?", raw_sz.strip()) else None
            self.style_stack.append(("font", col.strip() if col else None, sz))
        elif t == "span":
            raw_style = attr_map.get("style") or ""
            m_col = re.search(r"(?:^|;)\s*color\s*:\s*([^;]+)", raw_style, re.I)
            m_sz = re.search(r"(?:^|;)\s*font-size\s*:\s*(\d+(?:\.\d+)?)\s*(?:px)?", raw_style, re.I)
            sz = float(m_sz.group(1)) if m_sz else None
            self.style_stack.append(("span", m_col.group(1).strip() if m_col else None, sz))
        elif t == "br":
            self._newline()
        elif t in ("div", "p") and self.lines[-1]:
            self._newline()

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("b", "strong") and self.bold_depth > 0:
            self.bold_depth -= 1
        elif t in ("i", "em") and self.italic_depth > 0:
            self.italic_depth -= 1
        elif t == "code" and self.code_depth > 0:
            self.code_depth -= 1
        elif t in ("font", "span"):
            for i in range(len(self.style_stack) - 1, -1, -1):
                if self.style_stack[i][0] == t:
                    del self.style_stack[i]
                    break
        elif t in ("div", "p") and self.lines[-1]:
            self._newline()

    def handle_data(self, data: str) -> None:
        self._push_text(data)

    def handle_entityref(self, name: str) -> None:
        if name == "nbsp":
            self._push_text("\u00a0")
        else:
            self._push_text(unescape(f"&{name};"))

    def handle_charref(self, name: str) -> None:
        self._push_text(unescape(f"&#{name};"))

    def _push_text(self, chunk: str) -> None:
        parts = chunk.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        for idx, part in enumerate(parts):
            if idx > 0:
                self._newline()
            if not part:
                continue
            self.lines[-1].append(
                TextSpan(
                    text=part,
                    bold=self.bold_depth > 0,
                    italic=self.italic_depth > 0,
                    code=self.code_depth > 0,
                    color=self._active_color(),
                    font_size=self._active_size(),
                )
            )


def _parse_html_lines(raw_value: str) -> list[list[TextSpan]]:
    parser = _HtmlLiteParser()
    parser.feed(raw_value or "")
    parser.close()
    lines = parser.lines
    while lines and not lines[-1]:
        lines.pop()
    return lines or [[]]


def _line_plain_text(line: list[TextSpan]) -> str:
    return "".join(span.text for span in line)


def _estimate_char_factor(ch: str, bold: bool, code: bool) -> float:
    if "\u2460" <= ch <= "\u2473":
        return 0.96
    if code:
        return 0.60
    if ch in "iIl1|!.,:;'`":
        base = 0.28
    elif ch in " -·/()[]":
        base = 0.34
    elif ch in "MWGOQD":
        base = 0.78
    elif ch.isupper():
        base = 0.65
    elif ch in "mw":
        base = 0.76
    elif ch.isdigit():
        base = 0.56
    else:
        base = 0.53
    return base * (1.06 if bold else 1.0)


def _estimate_line_width(line: list[TextSpan], font_size: float, base_bold: bool = False) -> float:
    total = 0.0
    for span in line:
        is_b = base_bold or span.bold
        span_fs = span.font_size if span.font_size is not None else font_size
        for ch in span.text:
            total += _estimate_char_factor(ch, is_b, span.code) * span_fs
    return total


def _parse_style(style_str: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in (style_str or "").split(";"):
        token = item.strip()
        if not token:
            continue
        if "=" in token:
            k, v = token.split("=", 1)
            out[k.strip()] = v.strip()
        else:
            out[token] = "1"
    return out


def _is_container(cid: str, style: dict[str, str]) -> bool:
    fill = style.get("fillColor", "#ffffff")
    return (
        fill == "none"
        or style.get("container") == "1"
        or cid.startswith(CONTAINER_PREFIXES)
        or cid in CONTAINER_IDS
    )


def _color_id(hex_color: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]", "", hex_color or "333333") or "333333"


def _rects_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    pad: float = 0.0,
) -> bool:
    return (
        a[0] < b[2] + pad
        and a[2] > b[0] - pad
        and a[1] < b[3] + pad
        and a[3] > b[1] - pad
    )


def _clamp_pill_center(
    cx: float,
    cy: float,
    lbl_w: float,
    lbl_h: float,
    width: int,
    height: int,
) -> tuple[float, float]:
    min_x = 42.0 + lbl_w / 2.0
    max_x = float(width) - 18.0 - lbl_w / 2.0
    min_y = 48.0 + lbl_h / 2.0
    max_y = float(height) - 36.0 - lbl_h / 2.0
    clamped_x = min(max(cx, min_x), max_x) if min_x <= max_x else cx
    clamped_y = min(max(cy, min_y), max_y) if min_y <= max_y else cy
    return clamped_x, clamped_y


def _dist_point_to_rect(px: float, py: float, r: tuple[float, float, float, float]) -> float:
    dx = max(0.0, r[0] - px, px - r[2])
    dy = max(0.0, r[1] - py, py - r[3])
    return math.hypot(dx, dy)


def _dist_rect_to_segment(
    r: tuple[float, float, float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> float:
    x1, y1 = p1
    x2, y2 = p2
    if abs(y1 - y2) < 0.5:
        min_x, max_x = min(x1, x2), max(x1, x2)
        dx = max(0.0, r[0] - max_x, min_x - r[2])
        dy = max(0.0, r[1] - y1, y1 - r[3])
        return math.hypot(dx, dy)
    if abs(x1 - x2) < 0.5:
        min_y, max_y = min(y1, y2), max(y1, y2)
        dx = max(0.0, r[0] - x1, x1 - r[2])
        dy = max(0.0, r[1] - max_y, min_y - r[3])
        return math.hypot(dx, dy)
    return min(
        _dist_point_to_rect(x1 + (t / 8.0) * (x2 - x1), y1 + (t / 8.0) * (y2 - y1), r)
        for t in range(9)
    )


def _dist_pt_to_segment(px: float, py: float, p1: tuple[float, float], p2: tuple[float, float]) -> float:
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    seg2 = dx * dx + dy * dy
    if seg2 < 1e-6:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / seg2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _dist_pt_to_polyline(px: float, py: float, pts: list[tuple[float, float]]) -> float:
    if len(pts) < 2:
        return 0.0
    return min(_dist_pt_to_segment(px, py, a, b) for a, b in zip(pts, pts[1:]))


def _dist_rect_to_polyline(
    r: tuple[float, float, float, float],
    pts: list[tuple[float, float]],
) -> float:
    if len(pts) < 2:
        return 0.0
    return min(_dist_rect_to_segment(r, a, b) for a, b in zip(pts, pts[1:]))


def _choose_edge_pill(
    mx: float,
    my: float,
    lbl_w: float,
    lbl_h: float,
    width: int,
    height: int,
    obstacle_rects: list[tuple[float, float, float, float]],
    placed_pills: list[tuple[float, float, float, float]],
    pts: list[tuple[float, float]] | None = None,
    has_explicit_offset: bool = False,
) -> tuple[float, float]:
    def _pill_for(cx: float, cy: float) -> tuple[float, float, float, float]:
        return (cx - lbl_w / 2.0, cy - lbl_h / 2.0, cx + lbl_w / 2.0, cy + lbl_h / 2.0)

    anchors: list[tuple[float, float]] = [(mx, my)]
    if pts and not has_explicit_offset:
        seg_mids: list[tuple[float, float, float]] = []
        for a, b in zip(pts, pts[1:]):
            seg_len = abs(b[0] - a[0]) + abs(b[1] - a[1])
            if seg_len >= 28.0:
                seg_mids.append((seg_len, (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0))
        seg_mids.sort(key=lambda item: item[0], reverse=True)
        for _, sx, sy in seg_mids:
            if abs(sx - mx) > 2.0 or abs(sy - my) > 2.0:
                anchors.append((sx, sy))

    shifts: list[tuple[float, float]] = []
    for dx in (0.0, -10.0, 10.0, -18.0, 18.0, -28.0, 28.0, -40.0, 40.0):
        for dy in (0.0, -10.0, 10.0, -18.0, 18.0, -23.0, 23.0):
            shifts.append((dx, dy))
    shifts.sort(key=lambda d: d[0] * d[0] + d[1] * d[1])

    candidates: list[tuple[float, float]] = []
    for ax, ay in anchors:
        for dx, dy in shifts:
            candidates.append((ax + dx, ay + dy))

    for pad, max_dist in ((1.5, 22.0), (0.0, 23.5)):
        for raw_cx, raw_cy in candidates:
            cx, cy = _clamp_pill_center(raw_cx, raw_cy, lbl_w, lbl_h, width, height)
            pill = _pill_for(cx, cy)
            if pts and _dist_pt_to_polyline(cx, cy, pts) > max_dist:
                continue
            if any(_rects_overlap(pill, vr, pad=pad) for vr in obstacle_rects):
                continue
            if any(_rects_overlap(pill, pr, pad=pad) for pr in placed_pills):
                continue
            return cx, cy

    return _clamp_pill_center(mx, my, lbl_w, lbl_h, width, height)


def _render_tspans(
    line: list[TextSpan],
    default_color: str,
    base_bold: bool = False,
    base_fsize: float | None = None,
) -> str:
    if not line:
        return "&#160;"
    parts: list[str] = []
    for span in line:
        attrs: list[str] = []
        if span.bold and not base_bold:
            attrs.append('font-weight="700"')
        if span.italic:
            attrs.append('font-style="italic"')
        if span.code:
            attrs.append("font-family=\"'Cascadia Code',Consolas,ui-monospace,monospace\"")
        if span.color:
            attrs.append(f'fill="{escape(span.color)}"')
        elif span.code and not base_bold:
            attrs.append(f'fill="{escape(default_color)}"')
        if span.font_size is not None and (base_fsize is None or abs(span.font_size - base_fsize) > 0.2):
            attrs.append(f'font-size="{span.font_size:.1f}"'.replace(".0", ""))
        attr_str = (" " + " ".join(attrs)) if attrs else ""
        sub_parts = re.split(r"([\u2460-\u2473])", span.text)
        for sub in sub_parts:
            if not sub:
                continue
            if len(sub) == 1 and "\u2460" <= sub <= "\u2473":
                parts.append(
                    f'<tspan font-family="\'Segoe UI Symbol\',\'Segoe UI\',Arial,sans-serif" '
                    f'font-weight="700"{(" fill=\"" + escape(span.color) + "\"") if span.color else ""}>{escape(sub)}</tspan>'
                )
            else:
                parts.append(f"<tspan{attr_str}>{escape(sub)}</tspan>")
    return "".join(parts)


def _hex_indent_frac(w: float, style: dict[str, str]) -> float:
    raw_sz = float(style.get("size", str(min(22.0, w * 0.14))))
    indent = min(max(raw_sz if raw_sz > 1.0 else w * raw_sz, 10.0), w * 0.28)
    return indent / max(w, 1.0)


def _cyl_cap_h(h: float, style: dict[str, str]) -> float:
    raw_sz = float(style.get("size", "14"))
    return min(max(raw_sz if raw_sz > 1.0 else h * raw_sz, 10.0), h * 0.34)


def _doc_wave_h(h: float, style: dict[str, str], default_frac: str = "0.18") -> float:
    raw_s = float(style.get("size", default_frac))
    return min(max(h * raw_s if raw_s <= 1.0 else raw_s, 8.0), h * 0.30)


def _cloud_perimeter_samples() -> list[tuple[float, float]]:
    """Normalized [0..1]^2 silhouette samples matching SVG cloud cubic Beziers."""
    segs = (
        ((0.25, 0.28), (0.06, 0.28), (0.02, 0.52), (0.16, 0.62)),
        ((0.16, 0.62), (0.04, 0.76), (0.18, 0.94), (0.34, 0.86)),
        ((0.34, 0.86), (0.42, 0.96), (0.64, 0.96), (0.72, 0.86)),
        ((0.72, 0.86), (0.88, 0.92), (0.98, 0.74), (0.88, 0.60)),
        ((0.88, 0.60), (0.98, 0.44), (0.84, 0.24), (0.70, 0.28)),
        ((0.70, 0.28), (0.66, 0.08), (0.36, 0.06), (0.25, 0.28)),
    )
    out: list[tuple[float, float]] = []
    steps = 20
    for p0, p1, p2, p3 in segs:
        for i in range(steps):
            t = i / steps
            mt = 1.0 - t
            px = (mt ** 3) * p0[0] + 3 * (mt ** 2) * t * p1[0] + 3 * mt * (t ** 2) * p2[0] + (t ** 3) * p3[0]
            py = (mt ** 3) * p0[1] + 3 * (mt ** 2) * t * p1[1] + 3 * mt * (t ** 2) * p2[1] + (t ** 3) * p3[1]
            out.append((px, py))
    return out


_CLOUD_NORM_RING = _cloud_perimeter_samples()


def _anchor_point(
    box: tuple[float, float, float, float],
    ax: float,
    ay: float,
    shape_kind: str = "rect",
    style: dict[str, str] | None = None,
) -> tuple[float, float]:
    x, y, w, h = box
    st = style or {}
    u, v = ax - 0.5, ay - 0.5
    if abs(u) < 1e-6 and abs(v) < 1e-6:
        return (x + 0.5 * w, y + 0.5 * h)

    if shape_kind == "rhombus":
        if ax in (0.0, 1.0) and 0.0 < ay < 1.0:
            su = (0.5 - abs(v)) * (1.0 if u > 0 else -1.0)
            return (x + (0.5 + su) * w, y + ay * h)
        if ay in (0.0, 1.0) and 0.0 < ax < 1.0:
            sv = (0.5 - abs(u)) * (1.0 if v > 0 else -1.0)
            return (x + ax * w, y + (0.5 + sv) * h)
        k = 0.5 / max(abs(u) + abs(v), 1e-6)
        return (x + (0.5 + k * u) * w, y + (0.5 + k * v) * h)

    if shape_kind == "hexagon":
        s = _hex_indent_frac(w, st)
        if ax in (0.0, 1.0) and abs(v) <= 0.5:
            su = max(0.0, 0.5 - 2.0 * s * abs(v)) * (1.0 if u > 0 else -1.0)
            return (x + (0.5 + su) * w, y + ay * h)
        if ay in (0.0, 1.0):
            if abs(u) <= 0.5 - s + 1e-6:
                return (x + ax * w, y + ay * h)
            sv = max(0.0, (0.5 - abs(u)) / max(2.0 * s, 1e-6)) * (1.0 if v > 0 else -1.0)
            return (x + ax * w, y + (0.5 + sv) * h)
        k = min(0.5 / max(abs(v), 1e-6), 0.5 / max(abs(u) + 2.0 * s * abs(v), 1e-6))
        return (x + (0.5 + k * u) * w, y + (0.5 + k * v) * h)

    if shape_kind == "ellipse":
        k = 0.5 / max(math.hypot(u, v), 1e-6)
        return (x + (0.5 + k * u) * w, y + (0.5 + k * v) * h)

    if shape_kind == "cylinder3":
        ry = _cyl_cap_h(h, st) / 2.0
        tx = max(-1.0, min(1.0, (ax - 0.5) * 2.0))
        arc_dy = ry * math.sqrt(max(0.0, 1.0 - tx * tx))
        if abs(ay) < 1e-6:
            return (x + ax * w, y + ry - arc_dy)
        if abs(ay - 1.0) < 1e-6:
            return (x + ax * w, y + h - ry + arc_dy)
        if ax in (0.0, 1.0):
            clamped_y = min(max(y + ay * h, y + ry), y + h - ry)
            return (x + ax * w, clamped_y)
        return (x + ax * w, y + ay * h)

    if shape_kind == "document":
        if abs(ay - 1.0) < 1e-6 and 0.0 <= ax <= 1.0:
            wh = _doc_wave_h(h, st, "0.18")
            yr, ym, yc, yl = h - 0.55 * wh, h - 0.50 * wh, h - 1.15 * wh, h - 0.30 * wh
            if ax >= 0.5:
                t = (1.0 - ax) / 0.5
                y_loc = ((1 - t) ** 2) * yr + 2 * (1 - t) * t * yc + (t ** 2) * ym
            else:
                t = (0.5 - ax) / 0.5
                ymirror = 2.0 * ym - yc
                y_loc = ((1 - t) ** 2) * ym + 2 * (1 - t) * t * ymirror + (t ** 2) * yl
            return (x + ax * w, y + y_loc)
        return (x + ax * w, y + ay * h)

    if shape_kind == "cloud":
        best_px, best_py = x + ax * w, y + ay * h
        if ax in (0.0, 1.0) and 0.15 <= ay <= 0.90:
            side = [p for p in _CLOUD_NORM_RING if (p[0] >= 0.5 if ax == 1.0 else p[0] <= 0.5)]
            if side:
                nx, ny = min(side, key=lambda p: abs(p[1] - ay) * 3.0 + (1.0 - p[0] if ax == 1.0 else p[0]) * 0.4)
                return (x + nx * w, y + ny * h)
        if ay in (0.0, 1.0) and 0.10 <= ax <= 0.90:
            side = [p for p in _CLOUD_NORM_RING if (p[1] >= 0.5 if ay == 1.0 else p[1] <= 0.5)]
            if side:
                nx, ny = min(side, key=lambda p: abs(p[0] - ax) * 3.0 + (1.0 - p[1] if ay == 1.0 else p[1]) * 0.4)
                return (x + nx * w, y + ny * h)
        du, dv = u / max(math.hypot(u, v), 1e-6), v / max(math.hypot(u, v), 1e-6)
        best_score = -1e9
        for px, py in _CLOUD_NORM_RING:
            pu, pv = px - 0.5, py - 0.5
            r = math.hypot(pu, pv)
            if r < 1e-6:
                continue
            align = (pu * du + pv * dv) / r
            score = align * 10.0 + r
            if score > best_score:
                best_score = score
                best_px, best_py = x + px * w, y + py * h
        return (best_px, best_py)

    if shape_kind in ("multi-document", "chunkStack"):
        try:
            stack_n = max(2, min(6, int(st.get("stackCount", "3"))))
        except ValueError:
            stack_n = 3
        if shape_kind == "multi-document":
            dx = min(7.0, w * 0.055) if stack_n <= 3 else min(5.5, w * 0.045)
            dy = min(6.0, h * 0.075) if stack_n <= 3 else min(4.8, h * 0.062)
        else:
            dx = min(7.0, w * 0.055) if stack_n <= 3 else min(5.0, w * 0.045)
            dy = min(6.0, h * 0.075) if stack_n <= 3 else min(4.5, h * 0.060)
        sw, sh = w - (stack_n - 1) * dx, h - (stack_n - 1) * dy
        if abs(ax) < 1e-6:
            return (x if ay * h <= sh else x + (stack_n - 1) * dx, y + ay * h)
        if abs(ax - 1.0) < 1e-6:
            return (x + w if ay * h >= (stack_n - 1) * dy else x + sw, y + ay * h)
        if abs(ay) < 1e-6:
            return (x + ax * w, y if ax * w <= sw else y + (stack_n - 1) * dy)
        if abs(ay - 1.0) < 1e-6:
            px = x + ax * w
            py_base = y + h if ax * w >= (stack_n - 1) * dx else y + sh
            if shape_kind == "multi-document":
                wh = _doc_wave_h(sh, st, "0.17")
                return (px, py_base - 0.50 * wh)
            return (px, py_base)

    return (x + ax * w, y + ay * h)


def _auto_anchor(dx: float, dy: float, *, outgoing: bool) -> tuple[float, float]:
    s = 1.0 if outgoing else -1.0
    vx, vy = dx * s, dy * s
    if abs(vx) >= abs(vy):
        return (1.0, 0.5) if vx >= 0 else (0.0, 0.5)
    return (0.5, 1.0) if vy >= 0 else (0.5, 0.0)


def _resolve_edge_points(
    src_box: tuple[float, float, float, float] | None,
    tgt_box: tuple[float, float, float, float] | None,
    style: dict[str, str],
    waypoints: list[tuple[float, float]],
    source_pt: tuple[float, float] | None = None,
    target_pt: tuple[float, float] | None = None,
    src_kind: str = "rect",
    src_style: dict[str, str] | None = None,
    tgt_kind: str = "rect",
    tgt_style: dict[str, str] | None = None,
) -> list[tuple[float, float]]:
    has_exit = "exitX" in style or "exitY" in style
    has_entry = "entryX" in style or "entryY" in style
    src_c = (src_box[0] + src_box[2] / 2.0, src_box[1] + src_box[3] / 2.0) if src_box else source_pt
    tgt_c = (tgt_box[0] + tgt_box[2] / 2.0, tgt_box[1] + tgt_box[3] / 2.0) if tgt_box else target_pt

    if has_exit:
        ex = float(style.get("exitX", "0.5"))
        ey = float(style.get("exitY", "1.0"))
    elif src_c is not None and tgt_c is not None:
        ex, ey = _auto_anchor(tgt_c[0] - src_c[0], tgt_c[1] - src_c[1], outgoing=True)
    else:
        ex, ey = 0.5, 1.0

    if has_entry:
        nx = float(style.get("entryX", "0.5"))
        ny = float(style.get("entryY", "0.0"))
    elif src_c is not None and tgt_c is not None:
        nx, ny = _auto_anchor(tgt_c[0] - src_c[0], tgt_c[1] - src_c[1], outgoing=False)
    else:
        nx, ny = 0.5, 0.0

    p0 = (
        _anchor_point(src_box, ex, ey, src_kind, src_style)
        if src_box is not None
        else (source_pt if source_pt is not None else (waypoints[0] if waypoints else None))
    )
    p1 = (
        _anchor_point(tgt_box, nx, ny, tgt_kind, tgt_style)
        if tgt_box is not None
        else (target_pt if target_pt is not None else (waypoints[-1] if waypoints else None))
    )
    if p0 is None or p1 is None:
        return waypoints if len(waypoints) >= 2 else []

    if waypoints:
        pts = [p0, *waypoints, p1]
    elif abs(p0[0] - p1[0]) < 1.5 or abs(p0[1] - p1[1]) < 1.5 or style.get("edgeStyle") == "none":
        pts = [p0, p1]
    elif src_box is None and tgt_box is None:
        pts = [p0, p1]
    elif ex in (0.0, 1.0) and nx in (0.0, 1.0):
        mid_x = (p0[0] + p1[0]) / 2.0
        pts = [p0, (mid_x, p0[1]), (mid_x, p1[1]), p1]
    elif ey in (0.0, 1.0) and ny in (0.0, 1.0):
        mid_y = (p0[1] + p1[1]) / 2.0
        pts = [p0, (p0[0], mid_y), (p1[0], mid_y), p1]
    elif ex in (0.0, 1.0) and ny in (0.0, 1.0):
        pts = [p0, (p1[0], p0[1]), p1]
    else:
        pts = [p0, (p0[0], p1[1]), p1]

    cleaned: list[tuple[float, float]] = []
    for pt in pts:
        if not cleaned or abs(pt[0] - cleaned[-1][0]) > 0.5 or abs(pt[1] - cleaned[-1][1]) > 0.5:
            cleaned.append(pt)
    return cleaned


def _orthogonal_rounded_path(pts: list[tuple[float, float]], radius: float = 6.0) -> str:
    """Build an SVG path with smooth 6px quadratic corner fillets on multi-segment turns."""
    if len(pts) < 2:
        return ""
    if len(pts) == 2 or radius <= 0.0:
        return f"M {pts[0][0]:.1f},{pts[0][1]:.1f} " + " ".join(f"L {px:.1f},{py:.1f}" for px, py in pts[1:])

    cmds = [f"M {pts[0][0]:.1f},{pts[0][1]:.1f}"]
    for i in range(1, len(pts) - 1):
        p_prev = pts[i - 1]
        p_curr = pts[i]
        p_next = pts[i + 1]
        v1x, v1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        d1 = math.hypot(v1x, v1y)
        d2 = math.hypot(v2x, v2y)
        if d1 < 2.0 or d2 < 2.0:
            cmds.append(f"L {p_curr[0]:.1f},{p_curr[1]:.1f}")
            continue
        u1x, u1y = v1x / d1, v1y / d1
        u2x, u2y = v2x / d2, v2y / d2
        dot = u1x * u2x + u1y * u2y
        if dot > 0.99 or dot < -0.99:
            cmds.append(f"L {p_curr[0]:.1f},{p_curr[1]:.1f}")
            continue
        r = min(radius, d1 * 0.42, d2 * 0.42)
        q1x, q1y = p_curr[0] - r * u1x, p_curr[1] - r * u1y
        q2x, q2y = p_curr[0] + r * u2x, p_curr[1] + r * u2y
        cmds.append(f"L {q1x:.1f},{q1y:.1f} Q {p_curr[0]:.1f},{p_curr[1]:.1f} {q2x:.1f},{q2y:.1f}")
    cmds.append(f"L {pts[-1][0]:.1f},{pts[-1][1]:.1f}")
    return " ".join(cmds)


def _wavy_document_path(x: float, y: float, w: float, h: float, wave_h: float) -> str:
    yb_right = y + h - 0.55 * wave_h
    yb_mid = y + h - 0.50 * wave_h
    yb_ctrl = y + h - 1.15 * wave_h
    yb_left = y + h - 0.30 * wave_h
    return (
        f"M {x:.1f},{y:.1f} L {x + w:.1f},{y:.1f} L {x + w:.1f},{yb_right:.1f} "
        f"Q {x + 0.75 * w:.1f},{yb_ctrl:.1f} {x + 0.50 * w:.1f},{yb_mid:.1f} "
        f"T {x:.1f},{yb_left:.1f} Z"
    )


def _block_arrow_polygon(x: float, y: float, w: float, h: float, direction: str) -> str:
    d = direction.lower()
    if d in ("up", "north"):
        sx1, sx2, hy = x + 0.28 * w, x + 0.72 * w, y + 0.46 * h
        pts = [(x + w / 2, y), (x + w, hy), (sx2, hy), (sx2, y + h), (sx1, y + h), (sx1, hy), (x, hy)]
    elif d in ("right", "east"):
        sy1, sy2, hx = y + 0.28 * h, y + 0.72 * h, x + 0.54 * w
        pts = [(x, sy1), (hx, sy1), (hx, y), (x + w, y + h / 2), (hx, y + h), (hx, sy2), (x, sy2)]
    elif d in ("left", "west"):
        sy1, sy2, hx = y + 0.28 * h, y + 0.72 * h, x + 0.46 * w
        pts = [(x, y + h / 2), (hx, y), (hx, sy1), (x + w, sy1), (x + w, sy2), (hx, sy2), (hx, y + h)]
    else:
        sx1, sx2, hy = x + 0.28 * w, x + 0.72 * w, y + 0.54 * h
        pts = [(sx1, y), (sx2, y), (sx2, hy), (x + w, hy), (x + w / 2, y + h), (x, hy), (sx1, hy)]
    return " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)


def _detect_shape_kind(style: dict[str, str]) -> str:
    shape = style.get("shape", "")
    if "blockArrow" in style or shape == "flexArrow":
        return "flexArrow"
    if style.get("stepBadge") == "1" or shape == "stepBadge":
        return "stepBadge"
    if shape in ("manualInput", "trapezoid"):
        return shape
    if shape == "swimlane" or "swimlane" in style:
        return "swimlane"
    if shape == "curlyBracket":
        return "curlyBracket"
    if shape in ("note", "callout"):
        return "note"
    if shape == "cylinder3":
        return "cylinder3"
    if shape == "hexagon":
        return "hexagon"
    if shape == "mxgraph.flowchart.multi-document" or style.get("docStack") == "1":
        return "multi-document"
    if shape == "document":
        return "document"
    if style.get("chunkStack") == "1":
        return "chunkStack"
    if shape == "process":
        return "process"
    if shape == "cloud":
        return "cloud"
    if "ellipse" in style or shape == "ellipse":
        return "ellipse"
    if "rhombus" in style or shape == "rhombus":
        return "rhombus"
    return "rect"


def _render_card_icon(icon_name: str, x: float, y: float, color: str) -> str:
    """Render a crisp 16x16 stroke-only semantic icon anchored at (x, y)."""
    s = escape(color)
    sw = 'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" fill="none"'
    shapes: dict[str, str] = {
        "pdf": f'<path d="M{x+3:.1f},{y+1.5:.1f} h7 l3,3 v10 h-10 z M{x+10:.1f},{y+1.5:.1f} v3 h3 M{x+5.5:.1f},{y+8.5:.1f} h5 M{x+5.5:.1f},{y+11.5:.1f} h3.5" stroke="{s}" {sw}/>',
        "db": f'<ellipse cx="{x+8:.1f}" cy="{y+4:.1f}" rx="5" ry="2.2" stroke="{s}" {sw}/><path d="M{x+3:.1f},{y+4:.1f} v8 c0,1.2 2.2,2.2 5,2.2 s5,-1 5,-2.2 v-8 M{x+3:.1f},{y+8:.1f} c0,1.2 2.2,2.2 5,2.2 s5,-1 5,-2.2" stroke="{s}" {sw}/>',
        "table": f'<rect x="{x+2:.1f}" y="{y+2.5:.1f}" width="12" height="11" rx="1.5" stroke="{s}" {sw}/><path d="M{x+2:.1f},{y+6.2:.1f} h12 M{x+6:.1f},{y+6.2:.1f} v7.3 M{x+10:.1f},{y+6.2:.1f} v7.3" stroke="{s}" {sw}/>',
        "vector": f'<circle cx="{x+4:.1f}" cy="{y+12:.1f}" r="1.8" stroke="{s}" {sw}/><circle cx="{x+12:.1f}" cy="{y+4:.1f}" r="1.8" stroke="{s}" {sw}/><circle cx="{x+12:.1f}" cy="{y+12:.1f}" r="1.8" stroke="{s}" {sw}/><path d="M{x+5.3:.1f},{y+10.7:.1f} L{x+10.7:.1f},{y+5.3:.1f} M{x+5.8:.1f},{y+12:.1f} h4.4" stroke="{s}" {sw}/>',
        "llm": f'<rect x="{x+4:.1f}" y="{y+4:.1f}" width="8" height="8" rx="1.5" stroke="{s}" {sw}/><path d="M{x+6:.1f},{y+1.5:.1f} v2.5 M{x+10:.1f},{y+1.5:.1f} v2.5 M{x+6:.1f},{y+12:.1f} v2.5 M{x+10:.1f},{y+12:.1f} v2.5 M{x+1.5:.1f},{y+6:.1f} h2.5 M{x+1.5:.1f},{y+10:.1f} h2.5 M{x+12:.1f},{y+6:.1f} h2.5 M{x+12:.1f},{y+10:.1f} h2.5" stroke="{s}" {sw}/>',
        "shield": f'<path d="M{x+8:.1f},{y+1.8:.1f} l5.5,2.2 v4.2 c0,3.4 -2.3,5.6 -5.5,6.5 c-3.2,-0.9 -5.5,-3.1 -5.5,-6.5 v-4.2 z" stroke="{s}" {sw}/><path d="M{x+5.8:.1f},{y+8.2:.1f} l1.6,1.6 l3,-3.2" stroke="{s}" {sw}/>',
        "terminal": f'<rect x="{x+1.8:.1f}" y="{y+2.5:.1f}" width="12.4" height="11" rx="1.8" stroke="{s}" {sw}/><path d="M{x+4.8:.1f},{y+6.2:.1f} l2.4,2 l-2.4,2 M{x+8.2:.1f},{y+10.2:.1f} h3" stroke="{s}" {sw}/>',
        "browser": f'<rect x="{x+1.8:.1f}" y="{y+2.5:.1f}" width="12.4" height="11" rx="1.8" stroke="{s}" {sw}/><path d="M{x+1.8:.1f},{y+5.8:.1f} h12.4" stroke="{s}" {sw}/>',
        "filter": f'<path d="M{x+2.2:.1f},{y+3:.1f} h11.6 l-4.4,5.2 v4.5 l-2.8,-1.3 v-3.2 z" stroke="{s}" {sw}/>',
        "cpu": f'<rect x="{x+4:.1f}" y="{y+4:.1f}" width="8" height="8" rx="1.2" stroke="{s}" {sw}/><path d="M{x+6.5:.1f},{y+6.5:.1f} h3 v3 h-3 z M{x+8:.1f},{y+1.5:.1f} v2.5 M{x+8:.1f},{y+12:.1f} v2.5 M{x+1.5:.1f},{y+8:.1f} h2.5 M{x+12:.1f},{y+8:.1f} h2.5" stroke="{s}" {sw}/>',
        "gpu": f'<rect x="{x+2:.1f}" y="{y+4:.1f}" width="12" height="8" rx="1.5" stroke="{s}" {sw}/><circle cx="{x+6:.1f}" cy="{y+8:.1f}" r="2" stroke="{s}" {sw}/><circle cx="{x+10.8:.1f}" cy="{y+8:.1f}" r="1.4" stroke="{s}" {sw}/>',
        "split": f'<path d="M{x+2:.1f},{y+8:.1f} h4.5 l3,-3.8 h4 M{x+6.5:.1f},{y+8:.1f} l3,3.8 h4 M{x+11.8:.1f},{y+2.6:.1f} l2,1.6 l-2,1.6 M{x+11.8:.1f},{y+10.2:.1f} l2,1.6 l-2,1.6" stroke="{s}" {sw}/>',
        "cache": f'<path d="M{x+9.2:.1f},{y+2:.1f} l-4.8,6.5 h4 l-1.6,5.5 l5.2,-6.8 h-4 z" stroke="{s}" {sw}/>',
        "eval": f'<path d="M{x+2.5:.1f},{y+13.5:.1f} h11 M{x+4.2:.1f},{y+11.2:.1f} v-3.2 M{x+8:.1f},{y+11.2:.1f} v-6 M{x+11.8:.1f},{y+11.2:.1f} v-8" stroke="{s}" {sw}/>',
        "mail": f'<rect x="{x+2:.1f}" y="{y+3.2:.1f}" width="12" height="9.6" rx="1.5" stroke="{s}" {sw}/><path d="M{x+2.4:.1f},{y+3.8:.1f} l5.6,4.6 l5.6,-4.6" stroke="{s}" {sw}/>',
        "video": f'<rect x="{x+1.8:.1f}" y="{y+3.5:.1f}" width="9" height="9" rx="1.5" stroke="{s}" {sw}/><path d="M{x+10.8:.1f},{y+6.2:.1f} l3.4,-2 v7.6 l-3.4,-2 z" stroke="{s}" {sw}/>',
        "chart": f'<path d="M{x+2.2:.1f},{y+13:.1f} L{x+6:.1f},{y+8.5:.1f} L{x+9.2:.1f},{y+10.2:.1f} L{x+13.8:.1f},{y+4:.1f}" stroke="{s}" {sw}/><circle cx="{x+13.8:.1f}" cy="{y+4:.1f}" r="1.2" fill="{s}"/>',
    }
    return shapes.get(icon_name, "")


def _render_shape_geometry(
    shape_kind: str,
    style: dict[str, str],
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str,
    stroke: str,
    stroke_w: str,
    dash_attr: str,
) -> tuple[str, tuple[float, float, float, float], float]:
    """Return (geometry_svg, text_box=(tx, ty, tw, th), min_pad_x)."""
    rect_fill = "none" if fill == "none" else fill
    op_attrs = ""
    if "fillOpacity" in style:
        try:
            op_attrs += f' fill-opacity="{max(0.0, min(1.0, float(style["fillOpacity"]) / 100.0)):.2f}"'
        except ValueError:
            pass
    if "strokeOpacity" in style:
        try:
            op_attrs += f' stroke-opacity="{max(0.0, min(1.0, float(style["strokeOpacity"]) / 100.0)):.2f}"'
        except ValueError:
            pass
    stroke_attr = f'fill="{escape(rect_fill)}" stroke="{escape(stroke)}" stroke-width="{escape(stroke_w)}"{op_attrs}{dash_attr}'

    if shape_kind == "flexArrow":
        direction = style.get("blockArrow") or style.get("direction") or "down"
        poly = _block_arrow_polygon(x, y, w, h, direction)
        return (f'<polygon points="{poly}" {stroke_attr}/>', (x + 2, y + 2, w - 4, h - 4), 2.0)

    if shape_kind == "stepBadge":
        cx, cy = x + w / 2.0, y + h / 2.0
        r = min(w, h) / 2.0
        b_fill = "#f59e0b" if fill in ("none", "#ffffff") else fill
        b_stroke = "#1e293b" if stroke == "none" else stroke
        geom = f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{escape(b_fill)}" stroke="{escape(b_stroke)}" stroke-width="{escape(stroke_w)}"/>'
        return (geom, (x + 1.0, y + 1.0, max(6.0, w - 2.0), max(6.0, h - 2.0)), 1.0)

    if shape_kind == "manualInput":
        raw_sz = float(style.get("size", "11"))
        slope = min(max(raw_sz if raw_sz > 1.0 else h * raw_sz, 6.0), h * 0.28)
        d_dir = style.get("direction", "east").lower()
        if d_dir in ("west", "left"):
            pts = f"{x:.1f},{y:.1f} {x + w:.1f},{y + slope:.1f} {x + w:.1f},{y + h:.1f} {x:.1f},{y + h:.1f}"
        else:
            pts = f"{x:.1f},{y + slope:.1f} {x + w:.1f},{y:.1f} {x + w:.1f},{y + h:.1f} {x:.1f},{y + h:.1f}"
        return (f'<polygon points="{pts}" {stroke_attr}/>', (x + 8.0, y + slope * 0.6 + 3.0, w - 16.0, h - slope * 0.6 - 6.0), 8.0)

    if shape_kind == "trapezoid":
        raw_sz = float(style.get("size", "14"))
        inset = min(max(raw_sz if raw_sz > 1.0 else min(w, h) * raw_sz, 7.0), min(w, h) * 0.28)
        d_dir = style.get("direction", "east").lower()
        if d_dir in ("east", "right"):
            pts = f"{x:.1f},{y:.1f} {x + w:.1f},{y + inset * 0.65:.1f} {x + w:.1f},{y + h - inset * 0.65:.1f} {x:.1f},{y + h:.1f}"
            return (f'<polygon points="{pts}" {stroke_attr}/>', (x + 8.0, y + inset * 0.45 + 3.0, w - 16.0, h - inset * 0.9 - 6.0), 8.0)
        if d_dir in ("west", "left"):
            pts = f"{x:.1f},{y + inset * 0.65:.1f} {x + w:.1f},{y:.1f} {x + w:.1f},{y + h:.1f} {x:.1f},{y + h - inset * 0.65:.1f}"
            return (f'<polygon points="{pts}" {stroke_attr}/>', (x + 8.0, y + inset * 0.45 + 3.0, w - 16.0, h - inset * 0.9 - 6.0), 8.0)
        pts = f"{x + inset:.1f},{y:.1f} {x + w - inset:.1f},{y:.1f} {x + w:.1f},{y + h:.1f} {x:.1f},{y + h:.1f}"
        pad = inset * 0.65 + 6.0
        return (f'<polygon points="{pts}" {stroke_attr}/>', (x + pad, y + 4.0, w - 2.0 * pad, h - 8.0), pad)

    if shape_kind == "swimlane":
        hdr_h = min(max(float(style.get("startSize", "28")), 18.0), h * 0.45)
        rx = 8.0 if style.get("rounded") == "1" else 2.0
        body_fill = style.get("swimlaneFillColor", "#ffffff")
        hdr_fill = "#f1f5f9" if rect_fill == "none" else rect_fill
        geom = (
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" '
            f'fill="{escape(body_fill)}" stroke="{escape(stroke)}" stroke-width="{escape(stroke_w)}"{dash_attr}/>'
            f'<path d="M {x:.1f},{y + hdr_h:.1f} V {y + rx:.1f} Q {x:.1f},{y:.1f} {x + rx:.1f},{y:.1f} '
            f'H {x + w - rx:.1f} Q {x + w:.1f},{y:.1f} {x + w:.1f},{y + rx:.1f} V {y + hdr_h:.1f} Z" '
            f'fill="{escape(hdr_fill)}" stroke="{escape(stroke)}" stroke-width="{escape(stroke_w)}"/>'
        )
        return (geom, (x + 10.0, y + 2.0, max(20.0, w - 20.0), hdr_h - 4.0), 10.0)

    if shape_kind == "curlyBracket":
        d_dir = style.get("direction", "left").lower()
        cy = y + h / 2.0
        r = min(8.0, w * 0.45, h * 0.18)
        b_col = "#475569" if stroke == "none" else stroke
        if d_dir in ("right", "east"):
            d = (
                f"M {x:.1f},{y:.1f} Q {x + w * 0.5:.1f},{y:.1f} {x + w * 0.5:.1f},{y + r:.1f} "
                f"V {cy - r:.1f} Q {x + w * 0.5:.1f},{cy:.1f} {x + w:.1f},{cy:.1f} "
                f"Q {x + w * 0.5:.1f},{cy:.1f} {x + w * 0.5:.1f},{cy + r:.1f} "
                f"V {y + h - r:.1f} Q {x + w * 0.5:.1f},{y + h:.1f} {x:.1f},{y + h:.1f}"
            )
        else:
            d = (
                f"M {x + w:.1f},{y:.1f} Q {x + w * 0.5:.1f},{y:.1f} {x + w * 0.5:.1f},{y + r:.1f} "
                f"V {cy - r:.1f} Q {x + w * 0.5:.1f},{cy:.1f} {x:.1f},{cy:.1f} "
                f"Q {x + w * 0.5:.1f},{cy:.1f} {x + w * 0.5:.1f},{cy + r:.1f} "
                f"V {y + h - r:.1f} Q {x + w * 0.5:.1f},{y + h:.1f} {x + w:.1f},{y + h:.1f}"
            )
        geom = f'<path d="{d}" fill="none" stroke="{escape(b_col)}" stroke-width="{escape(stroke_w)}" stroke-linecap="round"/>'
        return (geom, (x, y, w, h), 2.0)

    if shape_kind == "note":
        fold = min(14.0, w * 0.18, h * 0.24)
        body = f"M {x:.1f},{y:.1f} H {x + w - fold:.1f} L {x + w:.1f},{y + fold:.1f} V {y + h:.1f} H {x:.1f} Z"
        crease = f"M {x + w - fold:.1f},{y:.1f} V {y + fold:.1f} H {x + w:.1f}"
        geom = (
            f'<path d="{body}" {stroke_attr}/>'
            f'<path d="{crease}" fill="none" stroke="{escape(stroke)}" stroke-width="{escape(stroke_w)}"/>'
        )
        return (geom, (x + 8.0, y + 6.0, max(16.0, w - fold - 12.0), max(14.0, h - 12.0)), 8.0)

    if shape_kind == "cylinder3":
        raw_sz = float(style.get("size", "14"))
        cap_h = min(max(raw_sz if raw_sz > 1.0 else h * raw_sz, 10.0), h * 0.34)
        ry = cap_h / 2.0
        rx = w / 2.0
        cy_top = y + ry
        cy_bot = y + h - ry
        outer = (
            f"M {x:.1f},{cy_top:.1f} A {rx:.1f},{ry:.1f} 0 0,1 {x + w:.1f},{cy_top:.1f} "
            f"L {x + w:.1f},{cy_bot:.1f} A {rx:.1f},{ry:.1f} 0 0,1 {x:.1f},{cy_bot:.1f} Z"
        )
        cap_highlight = (
            f'<ellipse cx="{x + rx:.1f}" cy="{cy_top:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" '
            f'fill="#ffffff" fill-opacity="0.34" stroke="none"/>'
            if rect_fill not in ("none", "#ffffff")
            else ""
        )
        inner_lip = f"M {x:.1f},{cy_top:.1f} A {rx:.1f},{ry:.1f} 0 0,0 {x + w:.1f},{cy_top:.1f}"
        geom = (
            f'<path d="{outer}" {stroke_attr}/>'
            f'{cap_highlight}'
            f'<path d="{inner_lip}" fill="none" stroke="{escape(stroke)}" stroke-width="{escape(stroke_w)}"{dash_attr}/>'
        )
        return (geom, (x + 8.0, y + cap_h + 2.0, w - 16.0, h - cap_h - ry * 0.45 - 4.0), 8.0)

    if shape_kind == "hexagon":
        raw_sz = float(style.get("size", str(min(22.0, w * 0.14))))
        indent = min(max(raw_sz if raw_sz > 1.0 else w * raw_sz, 10.0), w * 0.28)
        cy = y + h / 2.0
        pts = f"{x + indent:.1f},{y:.1f} {x + w - indent:.1f},{y:.1f} {x + w:.1f},{cy:.1f} {x + w - indent:.1f},{y + h:.1f} {x + indent:.1f},{y + h:.1f} {x:.1f},{cy:.1f}"
        pad = indent * 0.72 + 6.0
        return (f'<polygon points="{pts}" {stroke_attr}/>', (x + pad, y + 4.0, w - 2.0 * pad, h - 8.0), pad)

    if shape_kind == "multi-document":
        try:
            stack_n = max(2, min(6, int(style.get("stackCount", "3"))))
        except ValueError:
            stack_n = 3
        dx = min(7.0, w * 0.055) if stack_n <= 3 else min(5.5, w * 0.045)
        dy = min(6.0, h * 0.075) if stack_n <= 3 else min(4.8, h * 0.062)
        sw, sh = w - (stack_n - 1) * dx, h - (stack_n - 1) * dy
        raw_s = float(style.get("size", "0.17"))
        wave_h = min(max(sh * raw_s if raw_s <= 1.0 else raw_s, 8.0), sh * 0.30)
        back_fill = style.get("backFill", "").strip()
        try:
            front_k = max(1, int(style.get("frontCount", str(stack_n))))
        except ValueError:
            front_k = stack_n
        paths = []
        for i in range(stack_n):
            use_fill = back_fill if (back_fill and i < stack_n - front_k) else rect_fill
            s_attr = f'fill="{escape(use_fill)}" stroke="{escape(stroke)}" stroke-width="{escape(stroke_w)}"{op_attrs}{dash_attr}'
            paths.append(f'<path d="{_wavy_document_path(x + i * dx, y + i * dy, sw, sh, wave_h)}" {s_attr}/>')
        fx, fy = x + (stack_n - 1) * dx, y + (stack_n - 1) * dy
        return ("".join(paths), (fx + 8.0, fy + 4.0, sw - 16.0, sh - wave_h * 0.85 - 6.0), 8.0)

    if shape_kind == "document":
        raw_s = float(style.get("size", "0.18"))
        wave_h = min(max(h * raw_s if raw_s <= 1.0 else raw_s, 8.0), h * 0.30)
        d = _wavy_document_path(x, y, w, h, wave_h)
        return (f'<path d="{d}" {stroke_attr}/>', (x + 8.0, y + 4.0, w - 16.0, h - wave_h * 0.85 - 6.0), 8.0)

    if shape_kind == "chunkStack":
        try:
            stack_n = max(2, min(6, int(style.get("stackCount", "3"))))
        except ValueError:
            stack_n = 3
        dx = min(7.0, w * 0.055) if stack_n <= 3 else min(5.0, w * 0.045)
        dy = min(6.0, h * 0.075) if stack_n <= 3 else min(4.5, h * 0.060)
        cw, ch = w - (stack_n - 1) * dx, h - (stack_n - 1) * dy
        back_fill = style.get("backFill", "").strip()
        try:
            front_k = max(1, int(style.get("frontCount", str(stack_n))))
        except ValueError:
            front_k = stack_n
        rects = []
        for i in range(stack_n):
            use_fill = back_fill if (back_fill and i < stack_n - front_k) else rect_fill
            s_attr = f'fill="{escape(use_fill)}" stroke="{escape(stroke)}" stroke-width="{escape(stroke_w)}"{op_attrs}{dash_attr}'
            rects.append(f'<rect x="{x + i * dx:.1f}" y="{y + i * dy:.1f}" width="{cw:.1f}" height="{ch:.1f}" rx="8.0" {s_attr}/>')
        fx, fy = x + (stack_n - 1) * dx, y + (stack_n - 1) * dy
        return ("".join(rects), (fx + 8.0, fy + 4.0, cw - 16.0, ch - 8.0), 8.0)

    if shape_kind == "process":
        raw_sz = float(style.get("size", "12"))
        bar_w = min(max(raw_sz if raw_sz > 1.0 else w * raw_sz, 9.0), w * 0.16)
        geom = (
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="3.0" {stroke_attr}/>'
            f'<line x1="{x + bar_w:.1f}" y1="{y:.1f}" x2="{x + bar_w:.1f}" y2="{y + h:.1f}" stroke="{escape(stroke)}" stroke-width="{escape(stroke_w)}"{dash_attr}/>'
            f'<line x1="{x + w - bar_w:.1f}" y1="{y:.1f}" x2="{x + w - bar_w:.1f}" y2="{y + h:.1f}" stroke="{escape(stroke)}" stroke-width="{escape(stroke_w)}"{dash_attr}/>'
        )
        pad = bar_w + 5.0
        return (geom, (x + pad, y + 4.0, w - 2.0 * pad, h - 8.0), pad)

    if shape_kind == "ellipse":
        cx, cy = x + w / 2.0, y + h / 2.0
        geom = f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{w / 2.0:.1f}" ry="{h / 2.0:.1f}" {stroke_attr}/>'
        return (geom, (x + w * 0.13, y + h * 0.12, w * 0.74, h * 0.76), w * 0.13)

    if shape_kind == "cloud":
        def _pt(nx: float, ny: float) -> str:
            return f"{x + nx * w:.1f},{y + ny * h:.1f}"
        d = (
            f"M {_pt(0.25, 0.28)} "
            f"C {_pt(0.06, 0.28)} {_pt(0.02, 0.52)} {_pt(0.16, 0.62)} "
            f"C {_pt(0.04, 0.76)} {_pt(0.18, 0.94)} {_pt(0.34, 0.86)} "
            f"C {_pt(0.42, 0.96)} {_pt(0.64, 0.96)} {_pt(0.72, 0.86)} "
            f"C {_pt(0.88, 0.92)} {_pt(0.98, 0.74)} {_pt(0.88, 0.60)} "
            f"C {_pt(0.98, 0.44)} {_pt(0.84, 0.24)} {_pt(0.70, 0.28)} "
            f"C {_pt(0.66, 0.08)} {_pt(0.36, 0.06)} {_pt(0.25, 0.28)} Z"
        )
        return (f'<path d="{d}" {stroke_attr}/>', (x + w * 0.17, y + h * 0.24, w * 0.66, h * 0.54), w * 0.17)

    if shape_kind == "rhombus":
        cx, cy = x + w / 2.0, y + h / 2.0
        pts_attr = f"{cx:.1f},{y:.1f} {x + w:.1f},{cy:.1f} {cx:.1f},{y + h:.1f} {x:.1f},{cy:.1f}"
        return (f'<polygon points="{pts_attr}" {stroke_attr}/>', (x + w * 0.18, y + h * 0.14, w * 0.64, h * 0.72), w * 0.18)

    arc_size = float(style.get("arcSize", "8"))
    if style.get("rounded") == "1":
        rx = min(20.0, min(w, h) * (arc_size / 100.0) if arc_size >= 15 else 8.0)
    else:
        rx = 0.0
    accent = style.get("cardAccent", "").strip()
    if accent and shape_kind == "rect" and not _is_container("", style):
        card_rx = float(style.get("cardRadius", "10"))
        card_stroke = style.get("strokeColor", "#cbd5e1")
        card_sw = style.get("strokeWidth", "1.3")
        card_fill = "#ffffff" if fill == "none" else fill
        parts = [
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{card_rx:.1f}" '
            f'fill="{escape(card_fill)}" stroke="{escape(card_stroke)}" stroke-width="{escape(card_sw)}"{dash_attr}/>'
        ]
        accent_pos = style.get("cardAccentPos", "left")
        if accent_pos == "top":
            parts.append(
                f'<rect x="{x + 12.0:.1f}" y="{y + 1.5:.1f}" width="{max(16.0, w - 24.0):.1f}" height="3.5" rx="1.8" fill="{escape(accent)}"/>'
            )
            pad_top_extra = 7.0
            pad_left_extra = 0.0
        else:
            parts.append(
                f'<rect x="{x + 1.5:.1f}" y="{y + 10.0:.1f}" width="3.5" height="{max(14.0, h - 20.0):.1f}" rx="1.8" fill="{escape(accent)}"/>'
            )
            pad_top_extra = 0.0
            pad_left_extra = 7.0

        icon_name = style.get("icon", "").strip()
        badge_txt = style.get("badge", "").strip()
        header_row = bool(badge_txt) and h >= 84.0
        if icon_name:
            parts.append(_render_card_icon(icon_name, x + 10.0 + pad_left_extra, y + 8.0 + pad_top_extra, accent))
            if not header_row:
                pad_left_extra += 18.0

        if badge_txt:
            bw = max(24.0, len(badge_txt) * 7.2 + 12.0)
            bx = x + w - bw - 8.0
            by = y + 7.0 + pad_top_extra
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="18.0" rx="4" '
                f'fill="#f1f5f9" stroke="#e2e8f0" stroke-width="1"/>'
                f'<text x="{bx + bw / 2.0:.1f}" y="{by + 12.4:.1f}" text-anchor="middle" '
                f'font-family="\'Cascadia Code\',Consolas,ui-monospace,monospace" font-size="10" font-weight="700" '
                f'fill="#334155">{escape(badge_txt)}</text>'
            )
        if header_row:
            pad_top_extra += 22.0

        spec_chip = style.get("specChip", "").strip()
        pad_bot_extra = 4.0
        if spec_chip:
            cw = min(w - 20.0, max(54.0, len(spec_chip) * 6.5 + 14.0))
            cx_c = x + (w - cw) / 2.0
            cy_c = y + h - 24.0
            parts.append(
                f'<rect x="{cx_c:.1f}" y="{cy_c:.1f}" width="{cw:.1f}" height="17.0" rx="4" '
                f'fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>'
                f'<text x="{cx_c + cw / 2.0:.1f}" y="{cy_c + 12.0:.1f}" text-anchor="middle" '
                f'font-family="\'Cascadia Code\',Consolas,ui-monospace,monospace" font-size="10" '
                f'fill="#334155">{escape(spec_chip)}</text>'
            )
            pad_bot_extra = 26.0

        pad_l = max(12.0, float(style.get("spacingLeft", style.get("spacing", "10")))) + pad_left_extra
        pad_r = max(12.0, float(style.get("spacingRight", style.get("spacing", "10"))))
        return (
            "".join(parts),
            (x + pad_l, y + 6.0 + pad_top_extra, max(20.0, w - pad_l - pad_r), max(16.0, h - 10.0 - pad_top_extra - pad_bot_extra)),
            pad_l,
        )

    geom = f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" {stroke_attr}/>'
    pad = float(style.get("spacingLeft", style.get("spacing", "10")))
    return (geom, (x + pad, y + 4.0, w - 2.0 * pad, h - 8.0), pad)


def _render_flex_edge(
    p0: tuple[float, float],
    p1: tuple[float, float],
    fill: str,
    stroke: str,
    stroke_w: str,
    style: dict[str, str],
) -> str:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 4.0:
        return ""
    ux, uy = dx / dist, dy / dist
    nx, ny = -uy, ux
    stem_hw = min(float(style.get("width", "14")) / 2.0, dist * 0.25)
    head_len = min(16.0, dist * 0.45)
    head_hw = stem_hw * 2.1
    bx, by = p1[0] - head_len * ux, p1[1] - head_len * uy
    poly = [
        (p0[0] + stem_hw * nx, p0[1] + stem_hw * ny),
        (bx + stem_hw * nx, by + stem_hw * ny),
        (bx + head_hw * nx, by + head_hw * ny),
        p1,
        (bx - head_hw * nx, by - head_hw * ny),
        (bx - stem_hw * nx, by - stem_hw * ny),
        (p0[0] - stem_hw * nx, p0[1] - stem_hw * ny),
    ]
    pts_attr = " ".join(f"{px:.1f},{py:.1f}" for px, py in poly)
    poly_fill = "#ffffff" if fill == "none" else fill
    return f'<polygon points="{pts_attr}" fill="{escape(poly_fill)}" stroke="{escape(stroke)}" stroke-width="{escape(stroke_w)}"/>'


def load_pinned_typography() -> tuple[str | None, str | None]:
    ttf = ASSETS_TYPOGRAPHY / "Manrope-Variable.ttf"
    ofl = ASSETS_TYPOGRAPHY / "Manrope-OFL.txt"
    if not ttf.is_file() or not ofl.is_file():
        return None, None
    font_bytes = ttf.read_bytes()
    ofl_text = ofl.read_text(encoding="utf-8")
    data_uri = "data:font/ttf;base64," + base64.b64encode(font_bytes).decode("ascii")
    return data_uri, ofl_text


def render_drawio_to_svg(
    drawio_path: Path,
    data_uri: str | None = None,
    ofl_text: str | None = None,
    *,
    embed_font: bool = True,
    overflow_warnings: list[str] | None = None,
) -> str:
    if embed_font and (data_uri is None or ofl_text is None):
        data_uri, ofl_text = load_pinned_typography()
    use_embedded = bool(embed_font and data_uri and ofl_text)

    raw_xml = drawio_path.read_text(encoding="utf-8")
    leak = FORBIDDEN_LEAK_RE.search(raw_xml)
    if leak:
        raise ValueError(f"{drawio_path.name}: forbidden token {leak.group(0)!r}")
    if "\u2197" in raw_xml:
        raise ValueError(f"{drawio_path.name}: forbidden U+2197 arrow")

    root = ET.fromstring(raw_xml)
    model = root.find(".//mxGraphModel")
    if model is None:
        raise ValueError(f"Missing mxGraphModel in {drawio_path}")

    width = int(float(model.attrib.get("pageWidth", "1440")))
    height = int(float(model.attrib.get("pageHeight", "720")))
    bg = model.attrib.get("background", "#ffffff")
    canvas_border = model.attrib.get("canvasBorder", "1") != "0"
    is_v4_compact = drawio_path.stem in V4_COMPACT_STEMS
    if overflow_warnings is not None and is_v4_compact and width > 1040:
        overflow_warnings.append(f"canvas width {width}px exceeds v4 compact limit (<= 1040px)")

    raw_cells: dict[str, ET.Element] = {}
    all_cells = root.findall(".//mxCell")
    for cell in all_cells:
        cid = cell.attrib.get("id", "")
        if cid:
            raw_cells[cid] = cell

    origin_memo: dict[str, tuple[float, float]] = {}

    def _cell_world_origin(cid: str | None, visiting: set[str] | None = None) -> tuple[float, float]:
        if not cid or cid in ("0", "1"):
            return (0.0, 0.0)
        if cid in origin_memo:
            return origin_memo[cid]
        seen = visiting if visiting is not None else set()
        if cid in seen or cid not in raw_cells:
            return (0.0, 0.0)
        seen.add(cid)
        c = raw_cells[cid]
        px, py = _cell_world_origin(c.attrib.get("parent"), seen)
        geo_c = c.find("mxGeometry")
        if geo_c is not None and geo_c.attrib.get("relative") != "1":
            px += float(geo_c.attrib.get("x", "0"))
            py += float(geo_c.attrib.get("y", "0"))
        origin_memo[cid] = (px, py)
        return (px, py)

    vertices: list[tuple[str, str, dict[str, str], float, float, float, float]] = []
    vertex_boxes: dict[str, tuple[float, float, float, float]] = {}
    vertex_kinds: dict[str, tuple[str, dict[str, str]]] = {}
    edge_label_children: dict[str, str] = {}
    edges: list[
        tuple[
            str,
            str,
            str | None,
            str | None,
            dict[str, str],
            list[tuple[float, float]],
            tuple[float, float] | None,
            tuple[float, float] | None,
            tuple[float, float] | None,
        ]
    ] = []

    for cell in all_cells:
        cid = cell.attrib.get("id", "")
        style = _parse_style(cell.attrib.get("style", ""))
        val = cell.attrib.get("value", "")
        parent_id = cell.attrib.get("parent")
        geo = cell.find("mxGeometry")
        if cell.attrib.get("vertex") == "1" and geo is not None:
            if "edgeLabel" in style and parent_id and parent_id in raw_cells and raw_cells[parent_id].attrib.get("edge") == "1":
                if val:
                    edge_label_children[parent_id] = val
                continue
            ox, oy = _cell_world_origin(parent_id)
            gx = float(geo.attrib.get("x", "0"))
            gy = float(geo.attrib.get("y", "0"))
            gw = float(geo.attrib.get("width", "0"))
            gh = float(geo.attrib.get("height", "0"))
            box = (ox + gx, oy + gy, gw, gh)
            vertices.append((cid, val, style, *box))
            vertex_boxes[cid] = box
            vertex_kinds[cid] = (_detect_shape_kind(style), style)
        elif cell.attrib.get("edge") == "1" and geo is not None:
            ox, oy = _cell_world_origin(parent_id)
            pts: list[tuple[float, float]] = []
            arr = geo.find("Array[@as='points']")
            if arr is not None:
                for pt in arr.findall("mxPoint"):
                    pts.append((ox + float(pt.attrib.get("x", "0")), oy + float(pt.attrib.get("y", "0"))))
            sp_el = geo.find("mxPoint[@as='sourcePoint']")
            source_pt = (
                (ox + float(sp_el.attrib.get("x", "0")), oy + float(sp_el.attrib.get("y", "0")))
                if sp_el is not None
                else None
            )
            tp_el = geo.find("mxPoint[@as='targetPoint']")
            target_pt = (
                (ox + float(tp_el.attrib.get("x", "0")), oy + float(tp_el.attrib.get("y", "0")))
                if tp_el is not None
                else None
            )
            offset_el = geo.find("mxPoint[@as='offset']")
            offset = (
                (float(offset_el.attrib.get("x", "0")), float(offset_el.attrib.get("y", "0")))
                if offset_el is not None
                else None
            )
            edges.append((cid, val, cell.attrib.get("source"), cell.attrib.get("target"), style, pts, offset, source_pt, target_pt))

    resolved_edges: list[tuple[str, str, dict[str, str], list[tuple[float, float]], tuple[float, float] | None]] = []
    for cid, val, src_id, tgt_id, style, waypoints, offset, source_pt, target_pt in edges:
        effective_val = val or edge_label_children.get(cid, "")
        sk, ss = vertex_kinds.get(src_id or "", ("rect", {}))
        tk, ts = vertex_kinds.get(tgt_id or "", ("rect", {}))
        pts = _resolve_edge_points(
            vertex_boxes.get(src_id or ""),
            vertex_boxes.get(tgt_id or ""),
            style,
            waypoints,
            source_pt=source_pt,
            target_pt=target_pt,
            src_kind=sk,
            src_style=ss,
            tgt_kind=tk,
            tgt_style=ts,
        )
        if len(pts) >= 2:
            resolved_edges.append((cid, effective_val, style, pts, offset))
            if overflow_warnings is not None:
                sb = vertex_boxes.get(src_id or "")
                if sb is not None:
                    if not (sb[0] - 2.5 <= pts[0][0] <= sb[0] + sb[2] + 2.5 and sb[1] - 2.5 <= pts[0][1] <= sb[1] + sb[3] + 2.5):
                        overflow_warnings.append(f"{cid}: start endpoint {pts[0]} detached (>2.5px) from source {src_id!r}")
                tb = vertex_boxes.get(tgt_id or "")
                if tb is not None:
                    if not (tb[0] - 2.5 <= pts[-1][0] <= tb[0] + tb[2] + 2.5 and tb[1] - 2.5 <= pts[-1][1] <= tb[1] + tb[3] + 2.5):
                        overflow_warnings.append(f"{cid}: end endpoint {pts[-1]} detached (>2.5px) from target {tgt_id!r}")

    edge_colors = sorted({s.get("strokeColor", "#333333") for _, _, s, _, _ in resolved_edges} | {"#333333", "#666666", "#b85450"})
    defs_lines = []
    for col in edge_colors:
        cid_col = _color_id(col)
        defs_lines.append(
            f'  <marker id="arrow-{cid_col}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">'
            f'<path d="M 0 1 L 10 5 L 0 9 z" fill="{escape(col)}"/></marker>'
        )
        defs_lines.append(
            f'  <marker id="arrow-start-{cid_col}" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">'
            f'<path d="M 10 1 L 0 5 L 10 9 z" fill="{escape(col)}"/></marker>'
        )

    shadow_filter = (
        '  <filter id="card-shadow" x="-6%" y="-6%" width="112%" height="118%">'
        '<feDropShadow dx="0" dy="2" stdDeviation="2.5" flood-color="#1a2e1f" flood-opacity="0.08"/>'
        "</filter>"
    )
    font_css = (
        f'@font-face{{font-family:Manrope;src:url("{data_uri}") format("truetype");font-weight:200 800;font-style:normal;font-display:swap}}'
        " text{font-family:Manrope,'Segoe UI',system-ui,Arial,sans-serif;}"
        if use_embedded
        else "text{font-family:'Manrope','Segoe UI',system-ui,-apple-system,BlinkMacSystemFont,Arial,sans-serif;}"
    )

    svg_parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(drawio_path.stem)}">',
    ]
    if use_embedded and ofl_text is not None:
        svg_parts.append(f'<metadata id="manrope-font-license">{escape(ofl_text)}</metadata>')
    svg_parts.extend([
        "<defs>",
        f'  <style id="embedded-portfolio-font">{font_css}</style>',
        shadow_filter,
        *defs_lines,
        "</defs>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{escape(bg)}"/>',
    ])

    obstacle_rects: list[tuple[float, float, float, float]] = []

    for cid, val, style, x, y, w, h in vertices:
        fill = style.get("fillColor", "#ffffff")
        stroke = style.get("strokeColor", "#6c8ebf")
        stroke_w = style.get("strokeWidth", "1.8")
        ink = style.get("fontColor", "#172033")
        fsize = float(style.get("fontSize", "12"))
        is_bold = style.get("fontStyle") == "1"
        dash_pat = style.get("dashPattern", "8 4").strip()
        is_dashed = style.get("dashed") == "1"
        dash_attr = f' stroke-dasharray="{escape(dash_pat)}"' if is_dashed else ""
        is_group_frame = (
            ("group" in style)
            and style.get("fillColor", "none") == "none"
            and style.get("strokeColor", "none") == "none"
            and not val.strip()
        )
        if is_group_frame or w <= 0.0 or h <= 0.0:
            continue
        if (
            not canvas_border
            and cid in ("canvas_border", "frame", "outer_frame")
            and w >= width * 0.90
            and h >= height * 0.90
            and not val.strip()
        ):
            continue
        is_container = _is_container(cid, style) or ("group" in style)

        # Text-only annotations / headers / titles / legends
        if "text" in style:
            lines = _parse_html_lines(val)
            align = style.get("align", "left")
            anchor = "middle" if align == "center" else "end" if align == "right" else "start"
            tx = x + w / 2.0 if anchor == "middle" else (x + w - 4.0 if anchor == "end" else x)
            line_h = fsize * 1.35
            total_h = len(lines) * line_h
            start_y = y + (h - total_h) / 2.0 + fsize * 0.85
            nodes = []
            for idx, line in enumerate(lines):
                nodes.append(
                    f'<text x="{tx:.1f}" y="{start_y + idx * line_h:.1f}" text-anchor="{anchor}" '
                    f'font-size="{fsize:.0f}"{" font-weight=\"700\"" if is_bold else ""} fill="{escape(ink)}">'
                    f'{_render_tspans(line, ink, base_bold=is_bold)}</text>'
                )
            extra = (
                f' data-shape="text" data-bbox="{x:.1f},{y:.1f},{w:.1f},{h:.1f}"'
                if not is_container
                else ""
            )
            svg_parts.append(f'<g data-vertex="{escape(cid)}"{extra}>{"".join(nodes)}</g>')
            if not is_container:
                obstacle_rects.append((x, y, x + w, y + h))
            continue

        # Rotated vertical swimlane strip
        if style.get("horizontal") == "0":
            cx, cy = x + w / 2.0, y + h / 2.0
            rx = "3" if style.get("rounded") != "1" else "6"
            rect_fill = "none" if fill == "none" else fill
            strip_text = " · ".join(_line_plain_text(l).strip() for l in _parse_html_lines(val) if _line_plain_text(l).strip()) if val else ""
            svg_parts.append(
                f'<g data-vertex="{escape(cid)}">'
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
                f'fill="{escape(rect_fill)}" stroke="{escape(stroke)}" stroke-width="{escape(stroke_w)}"/>'
                f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" dominant-baseline="central" '
                f'font-size="{fsize:.0f}" font-weight="700" fill="{escape(ink)}" '
                f'transform="rotate(-90 {cx:.1f} {cy:.1f})">{escape(strip_text)}</text></g>'
            )
            continue

        shape_kind = _detect_shape_kind(style)
        geom_svg, text_box, min_pad_x = _render_shape_geometry(
            shape_kind, style, x, y, w, h, fill, stroke, stroke_w, dash_attr
        )
        apply_shadow = (
            (not is_container)
            and fill != "none"
            and shape_kind not in ("flexArrow", "curlyBracket", "stepBadge")
            and style.get("shadow", "1") != "0"
        )
        if apply_shadow:
            geom_svg = f'<g filter="url(#card-shadow)">{geom_svg}</g>'

        tx_b, ty_b, tw_b, th_b = text_box
        lines = _parse_html_lines(val) if val else []
        text_nodes: list[str] = []
        if lines and (_line_plain_text(lines[0]) or len(lines) > 1):
            align = style.get("align", "center")
            valign = style.get("verticalAlign", "middle")
            pad_top = float(style.get("spacingTop", "4"))
            anchor = "start" if align == "left" else "end" if align == "right" else "middle"
            tx = tx_b if anchor == "start" else (tx_b + tw_b if anchor == "end" else tx_b + tw_b / 2.0)

            line_sizes = [
                max((span.font_size if span.font_size is not None else fsize) for span in line)
                if line
                else fsize
                for line in lines
            ]
            line_heights = [lfs * 1.32 for lfs in line_sizes]
            total_h = sum(line_heights)
            if valign == "top":
                cur_top = ty_b + pad_top
            else:
                cur_top = ty_b + (th_b - total_h) / 2.0

            if overflow_warnings is not None and not is_container and shape_kind not in ("flexArrow", "stepBadge", "curlyBracket"):
                if is_v4_compact and fsize < 12.5:
                    overflow_warnings.append(
                        f"{cid} ({shape_kind}): primary fontSize {fsize:.1f}px below 12.5px compact minimum"
                    )
                if total_h > th_b * 1.12:
                    overflow_warnings.append(
                        f"{cid} ({shape_kind}): text height {total_h:.1f}px exceeds usable height {th_b:.1f}px"
                    )
                acc_y = cur_top
                for idx, line in enumerate(lines):
                    lfs = line_sizes[idx]
                    lh = line_heights[idx]
                    est_w = _estimate_line_width(line, fsize, base_bold=is_bold)
                    avail_w = tw_b
                    if shape_kind == "rhombus":
                        line_cy = acc_y + lh / 2.0
                        dy_frac = abs(line_cy - (y + h / 2.0)) / max(1.0, h / 2.0)
                        avail_w = max(w * 0.25, w * (1.0 - dy_frac) - 16.0)
                    elif shape_kind == "ellipse":
                        line_cy = acc_y + lh / 2.0
                        dy_frac = min(0.95, abs(line_cy - (y + h / 2.0)) / max(1.0, h / 2.0))
                        avail_w = max(w * 0.25, w * math.sqrt(max(0.1, 1.0 - dy_frac * dy_frac)) - 12.0)
                    if est_w > avail_w * 1.08:
                        overflow_warnings.append(
                            f"{cid} ({shape_kind}): line overflow ({est_w:.1f}px > {avail_w:.1f}px): {_line_plain_text(line)[:48]!r}"
                        )
                    acc_y += lh

            if is_container and shape_kind == "rect" and style.get("zonePill"):
                zp_txt = style.get("zonePill", "").strip()
                if zp_txt:
                    zp_fill = style.get("zonePillFill", "#eef2ff")
                    zp_col = style.get("zonePillColor", stroke)
                    zp_w = max(72.0, len(zp_txt) * 6.5 + 16.0)
                    zp_x = x + w - zp_w - 10.0
                    zp_y = y + 6.0
                    geom_svg += (
                        f'<rect x="{zp_x:.1f}" y="{zp_y:.1f}" width="{zp_w:.1f}" height="18.0" rx="4" '
                        f'fill="{escape(zp_fill)}" stroke="{escape(zp_col)}" stroke-width="0.8"/>'
                        f'<text x="{zp_x + zp_w / 2.0:.1f}" y="{zp_y + 12.2:.1f}" text-anchor="middle" '
                        f'font-family="\'Cascadia Code\',Consolas,ui-monospace,monospace" font-size="9.5" font-weight="700" '
                        f'fill="{escape(zp_col)}">{escape(zp_txt)}</text>'
                    )

            acc_y = cur_top
            for idx, line in enumerate(lines):
                lfs = line_sizes[idx]
                lh = line_heights[idx]
                y_base = acc_y + lfs * 0.90
                text_nodes.append(
                    f'<text x="{tx:.1f}" y="{y_base:.1f}" text-anchor="{anchor}" '
                    f'font-size="{fsize:.0f}"{" font-weight=\"700\"" if is_bold else ""} fill="{escape(ink)}">'
                    f'{_render_tspans(line, ink, base_bold=is_bold, base_fsize=fsize)}</text>'
                )
                acc_y += lh

        bbox_attrs = (
            f' data-shape="{escape(shape_kind)}" data-bbox="{x:.1f},{y:.1f},{w:.1f},{h:.1f}"'
            if not is_container
            else ""
        )
        svg_parts.append(f'<g data-vertex="{escape(cid)}"{bbox_attrs}>{geom_svg}{"".join(text_nodes)}</g>')
        if not is_container:
            obstacle_rects.append((x, y, x + w, y + h))

    # Render edges & collision-free pills
    placed_pills: list[tuple[float, float, float, float]] = []
    for cid, val, style, pts, offset in resolved_edges:
        col = style.get("strokeColor", "#333333")
        stroke_w = float(style.get("strokeWidth", "2.5"))
        dash_pat = style.get("dashPattern", "8 4").strip()
        dash_attr = f' stroke-dasharray="{escape(dash_pat)}"' if style.get("dashed") == "1" else ""

        pill_svg = ""
        pill_bbox_attr = ""
        if val:
            lines = _parse_html_lines(val)
            best_mid = ((pts[0][0] + pts[1][0]) / 2.0, (pts[0][1] + pts[1][1]) / 2.0)
            best_len = -1.0
            for p1, p2 in zip(pts, pts[1:]):
                seg = abs(p2[0] - p1[0]) + abs(p2[1] - p1[1])
                if seg > best_len:
                    best_len = seg
                    best_mid = ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)
            mx, my = best_mid
            if offset is not None:
                mx += offset[0]
                my += offset[1]

            efont = float(style.get("fontSize", "11"))
            is_plain = style.get("plainEdgeLabel") == "1" or style.get("labelBackgroundColor") == "none"
            is_ebold = style.get("fontStyle") == "1"
            efont_col = style.get("fontColor", "#1E293B" if is_plain else "#1a2e1f")
            max_line_w = max(_estimate_line_width(line, efont, base_bold=is_ebold) for line in lines)
            lbl_w = max(42.0 if is_plain else 62.0, max_line_w + (10.0 if is_plain else 18.0))
            line_h = efont * 1.34
            lbl_h = max(18.0 if is_plain else 22.0, len(lines) * line_h + (4.0 if is_plain else 10.0))

            has_offset = offset is not None and (abs(offset[0]) > 0.5 or abs(offset[1]) > 0.5)
            cx, cy = _choose_edge_pill(
                mx,
                my,
                lbl_w,
                lbl_h,
                width,
                height,
                obstacle_rects,
                placed_pills,
                pts=pts,
                has_explicit_offset=has_offset,
            )
            px0, py0, px1, py1 = cx - lbl_w / 2.0, cy - lbl_h / 2.0, cx + lbl_w / 2.0, cy + lbl_h / 2.0
            placed_pills.append((px0, py0, px1, py1))
            pill_bbox_attr = f' data-pill-bbox="{px0:.1f},{py0:.1f},{lbl_w:.1f},{lbl_h:.1f}"'
            if overflow_warnings is not None:
                path_dist = _dist_pt_to_polyline(cx, cy, pts)
                if path_dist > 24.0:
                    overflow_warnings.append(
                        f"{cid} (edge pill): center detached {path_dist:.1f}px from arrow polyline (max 24px)"
                    )

            t_start_y = cy - (len(lines) * line_h) / 2.0 + efont * 0.88
            ebold_attr = ' font-weight="700"' if is_ebold else ""
            text_els = [
                f'<text x="{cx:.1f}" y="{t_start_y + idx * line_h:.1f}" text-anchor="middle" '
                f'font-size="{efont:.0f}"{ebold_attr} fill="{escape(efont_col)}">'
                f'{_render_tspans(line, efont_col, base_bold=is_ebold)}</text>'
                for idx, line in enumerate(lines)
            ]
            if is_plain:
                cut_w = max_line_w + 8.0
                cut_h = len(lines) * line_h + 4.0
                cut_x = cx - cut_w / 2.0
                cut_y = cy - cut_h / 2.0
                pill_svg = (
                    f'<rect x="{cut_x:.1f}" y="{cut_y:.1f}" '
                    f'width="{cut_w:.1f}" height="{cut_h:.1f}" rx="3" fill="{escape(bg)}" '
                    f'stroke="none"/>' + "".join(text_els)
                )
            else:
                pill_svg = (
                    f'<rect x="{px0:.1f}" y="{py0:.1f}" '
                    f'width="{lbl_w:.1f}" height="{lbl_h:.1f}" rx="4" fill="#ffffff" '
                    f'stroke="#cbd5e1" stroke-width="1"/>' + "".join(text_els)
                )

        if style.get("shape") == "flexArrow":
            flex_poly = _render_flex_edge(
                pts[0],
                pts[-1],
                style.get("fillColor", "#ffffff"),
                col,
                str(stroke_w),
                style,
            )
            svg_parts.append(f'<g data-edge="{escape(cid)}"{pill_bbox_attr}>{flex_poly}{pill_svg}</g>')
            continue

        start_arrow = style.get("startArrow", "none")
        end_arrow = style.get("endArrow", "classic")
        m_start = f' marker-start="url(#arrow-start-{_color_id(col)})"' if start_arrow != "none" else ""
        m_end = f' marker-end="url(#arrow-{_color_id(col)})"' if end_arrow != "none" else ""
        d_path = _orthogonal_rounded_path(pts, radius=8.0)
        svg_parts.append(
            f'<g data-edge="{escape(cid)}"{pill_bbox_attr}>'
            f'<path d="{d_path}" fill="none" stroke="{escape(col)}" '
            f'stroke-width="{stroke_w:.1f}" stroke-linejoin="round"{dash_attr}{m_start}{m_end}/>'
            f'{pill_svg}</g>'
        )

    svg_parts.append("</svg>")
    svg_text = "\n".join(svg_parts) + "\n"
    ET.fromstring(svg_text)
    return svg_text


def _parse_bbox_attr(raw: str) -> tuple[float, float, float, float]:
    x, y, w, h = (float(v) for v in raw.split(","))
    return (x, y, x + w, y + h)


def validate_svg_and_drawio(
    drawio_path: Path,
    svg_text: str,
    overflow_warnings: list[str] | None = None,
) -> list[str]:
    """Validate XML well-formedness, leaks, arrows, entities, pill collisions, and text widths."""
    errors: list[str] = []
    raw_xml = drawio_path.read_text(encoding="utf-8")
    try:
        ET.fromstring(raw_xml)
    except ET.ParseError as exc:
        errors.append(f"{drawio_path.name}: malformed Draw.io XML ({exc})")
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError as exc:
        errors.append(f"{drawio_path.name}: malformed SVG XML ({exc})")
        return errors

    for label, blob in (("drawio", raw_xml), ("svg", svg_text)):
        leak = FORBIDDEN_LEAK_RE.search(blob)
        if leak:
            errors.append(f"{drawio_path.name} ({label}): forbidden token {leak.group(0)!r}")
        if "\u2197" in blob:
            errors.append(f"{drawio_path.name} ({label}): forbidden U+2197 glyph")
        if drawio_path.stem not in LEGACY_UNMANAGED_STEMS:
            beige = LEGACY_BEIGE_RE.search(blob)
            if beige:
                errors.append(f"{drawio_path.name} ({label}): forbidden legacy beige color {beige.group(0)!r}")
    if "&amp;amp;" in svg_text:
        errors.append(f"{drawio_path.name} (svg): double-escaped &amp;amp; entity")

    nodes: list[tuple[str, tuple[float, float, float, float]]] = []
    pills: list[tuple[str, tuple[float, float, float, float]]] = []
    for g in root.findall("svg:g", SVG_NS):
        dv = g.attrib.get("data-vertex", "")
        db = g.attrib.get("data-bbox")
        if dv and db:
            nodes.append((dv, _parse_bbox_attr(db)))
        de = g.attrib.get("data-edge", "")
        pb = g.attrib.get("data-pill-bbox")
        if de and pb:
            pills.append((de, _parse_bbox_attr(pb)))

    for p_id, p_box in pills:
        for n_id, n_box in nodes:
            if _rects_overlap(p_box, n_box):
                errors.append(f"{drawio_path.name}: pill {p_id!r} overlaps node {n_id!r}")
    for i in range(len(pills)):
        for j in range(i + 1, len(pills)):
            if _rects_overlap(pills[i][1], pills[j][1]):
                errors.append(f"{drawio_path.name}: pill {pills[i][0]!r} overlaps {pills[j][0]!r}")

    for warn in overflow_warnings or ():
        errors.append(f"{drawio_path.name}: {warn}")
    return errors


def compile_directory(
    figures_dir: Path = FIGURES_DIR,
    names: list[str] | None = None,
    *,
    embed_font: bool = True,
    check: bool = False,
    dry_run: bool = False,
) -> tuple[list[Path], list[str]]:
    data_uri, ofl_text = load_pinned_typography() if embed_font else (None, None)
    targets = (
        [figures_dir / f"{stem}.drawio" for stem in names]
        if names
        else [p for p in sorted(figures_dir.glob("*.drawio")) if p.stem not in LEGACY_UNMANAGED_STEMS]
    )
    outputs: list[Path] = []
    all_errors: list[str] = []
    for drawio_path in targets:
        warnings: list[str] | None = [] if check else None
        svg_text = render_drawio_to_svg(
            drawio_path,
            data_uri=data_uri,
            ofl_text=ofl_text,
            embed_font=embed_font,
            overflow_warnings=warnings,
        )
        if check:
            all_errors.extend(validate_svg_and_drawio(drawio_path, svg_text, warnings))
        out_path = drawio_path.with_suffix(".svg")
        if not dry_run:
            with out_path.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write(svg_text)
        outputs.append(out_path)
    return outputs, all_errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile Kunling Semantic Draw.io XML files to portable SVGs.")
    parser.add_argument("stems", nargs="*", help="Figure stems under figures/ (or paths ending in .drawio)")
    parser.add_argument("--all", action="store_true", help="Compile all *.drawio files inside figures/")
    parser.add_argument("--no-embed-font", action="store_true", help="Omit Base64 Manrope font and use system sans fallback")
    parser.add_argument("--check", action="store_true", help="Validate XML, leaks, arrows, entities, pill overlaps, and text fit")
    parser.add_argument("--dry-run", action="store_true", help="Validate without overwriting .svg files on disk")
    args = parser.parse_args()

    embed = not args.no_embed_font
    if args.stems:
        explicit_paths = [Path(s) for s in args.stems if s.endswith(".drawio") and (Path(s).is_file() or "/" in s or "\\" in s)]
        if explicit_paths and len(explicit_paths) == len(args.stems):
            data_uri, ofl_text = load_pinned_typography() if embed else (None, None)
            errors: list[str] = []
            for p in explicit_paths:
                warnings: list[str] | None = [] if args.check else None
                svg_text = render_drawio_to_svg(p, data_uri=data_uri, ofl_text=ofl_text, embed_font=embed, overflow_warnings=warnings)
                if args.check:
                    errors.extend(validate_svg_and_drawio(p, svg_text, warnings))
                out = p.with_suffix(".svg")
                if not args.dry_run:
                    with out.open("w", encoding="utf-8", newline="\n") as fh:
                        fh.write(svg_text)
                print(f"Compiled {out} ({len(svg_text.encode('utf-8'))} B)")
            if errors:
                for err in errors:
                    print(f"CHECK FAIL: {err}", file=sys.stderr)
                sys.exit(1)
            if args.check:
                print(f"CHECK PASS: {len(explicit_paths)} diagram(s) verified clean.")
            return
        stems = [Path(s).stem if s.endswith(".drawio") else s for s in args.stems]
    elif args.all:
        stems = None
    else:
        stems = DEFAULT_STEMS

    paths, errors = compile_directory(
        FIGURES_DIR,
        stems,
        embed_font=embed,
        check=args.check,
        dry_run=args.dry_run,
    )
    for p in paths:
        rel = p.relative_to(REPO_ROOT) if p.is_relative_to(REPO_ROOT) else p
        size_info = f" ({p.stat().st_size} B)" if p.is_file() else ""
        print(f"Compiled {rel}{size_info}")
    if errors:
        for err in errors:
            print(f"CHECK FAIL: {err}", file=sys.stderr)
        sys.exit(1)
    if args.check:
        print(f"CHECK PASS: {len(paths)} diagram(s) verified clean.")


if __name__ == "__main__":
    main()
