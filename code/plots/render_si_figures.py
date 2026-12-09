"""Pure-Python exact vector SVG generator for streamlined Supplementary Figures S1-S5.

Matches main-figure visual rules (clean_style.py):
- Boxed axes with inward ticks (top & right spines included)
- Arial typography, crisp ink #252B30, unified palette
- Outputs composite SVG (with bold panel letters) and letter-free individual panel SVGs + PANELS.json
"""

import csv
import argparse
import json
import math
import os
import shutil
import xml.sax.saxutils as sax
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = str(ROOT / "output/supplementary")

# Shared main-figure palette
INK = "#252B30"
GRAY = "#7B858B"
LIGHT = "#C7CED0"
FAINT = "#E6EAEB"
PURPLE = "#6C3483"
PALE_PURPLE = "#E9E0EF"
TEAL = "#317F79"
BLUE = "#216B91"
MBLUE = "#4A84B2"
ORANGE = "#B15A32"
CRIMSON = "#BF4054"

# Perceptually uniform viridis-like RGB stops for [0, 1]
VIRIDIS_STOPS = [
    (0.00, (68, 1, 84)),
    (0.25, (59, 82, 139)),
    (0.50, (33, 145, 140)),
    (0.75, (94, 201, 98)),
    (1.00, (253, 231, 37)),
]


def viridis_hex(t):
    t = max(0.0, min(1.0, float(t)))
    for i in range(len(VIRIDIS_STOPS) - 1):
        t0, c0 = VIRIDIS_STOPS[i]
        t1, c1 = VIRIDIS_STOPS[i + 1]
        if t <= t1:
            u = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            r = round(c0[0] + u * (c1[0] - c0[0]))
            g = round(c0[1] + u * (c1[1] - c0[1]))
            b = round(c0[2] + u * (c1[2] - c0[2]))
            return f"#{r:02X}{g:02X}{b:02X}"
    return "#FDE725"


def esc(s):
    return sax.escape(str(s))


def read_csv(rel):
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(rel):
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as f:
        return json.load(f)


class PanelCanvas:
    """Coordinate mapper and SVG primitive emitter for a single axes box."""

    def __init__(self, ax_x, ax_y, ax_w, ax_h, xlim, ylim, xlog=False, ylog=False, invert_x=False):
        self.ax_x = ax_x
        self.ax_y = ax_y
        self.ax_w = ax_w
        self.ax_h = ax_h
        self.xlim = xlim
        self.ylim = ylim
        self.xlog = xlog
        self.ylog = ylog
        self.invert_x = invert_x
        self.bg_elems = []
        self.data_elems = []
        self.fg_elems = []

    def sx(self, x):
        x0, x1 = self.xlim
        if self.xlog:
            u = (math.log10(x) - math.log10(x0)) / (math.log10(x1) - math.log10(x0))
        else:
            u = (x - x0) / (x1 - x0)
        if self.invert_x:
            u = 1.0 - u
        return self.ax_x + u * self.ax_w

    def sy(self, y):
        y0, y1 = self.ylim
        if self.ylog:
            v = (math.log10(y) - math.log10(y0)) / (math.log10(y1) - math.log10(y0))
        else:
            v = (y - y0) / (y1 - y0)
        return self.ax_y + self.ax_h * (1.0 - v)

    def _in_box_x(self, px):
        return self.ax_x - 0.1 <= px <= self.ax_x + self.ax_w + 0.1

    def _in_box_y(self, py):
        return self.ax_y - 0.1 <= py <= self.ax_y + self.ax_h + 0.1

    def clip_segment(self, x0, y0, x1, y1):
        """Liang-Barsky clip in pixel coordinates to axes box."""
        xmin, xmax = self.ax_x, self.ax_x + self.ax_w
        ymin, ymax = self.ax_y, self.ax_y + self.ax_h
        dx, dy = x1 - x0, y1 - y0
        t0, t1 = 0.0, 1.0
        for p, q in [(-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)]:
            if abs(p) < 1e-12:
                if q < 0:
                    return None
            else:
                t = q / p
                if p < 0:
                    if t > t1: return None
                    if t > t0: t0 = t
                else:
                    if t < t0: return None
                    if t < t1: t1 = t
        return (x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy)

    def rect(self, x, y, w, h, fill="white", stroke="none", sw=0, fill_opacity=1.0, layer="bg"):
        fo = f' fill-opacity="{fill_opacity:.3f}"' if fill_opacity < 1.0 else ""
        s = f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}"{fo} stroke="{stroke}" stroke-width="{sw}"/>'
        getattr(self, f"{layer}_elems").append(s)

    def vspan(self, x_lo, x_hi, fill=PALE_PURPLE, alpha=0.55):
        px0, px1 = self.sx(x_lo), self.sx(x_hi)
        xL, xR = max(self.ax_x, min(px0, px1)), min(self.ax_x + self.ax_w, max(px0, px1))
        if xR > xL:
            self.rect(xL, self.ax_y, xR - xL, self.ax_h, fill=fill, fill_opacity=alpha, layer="bg")

    def polyline(self, xs, ys, color=INK, sw=1.1, dash=None, alpha=1.0, layer="data"):
        pts = [(self.sx(x), self.sy(y)) for x, y in zip(xs, ys)]
        segs = []
        cur = []
        for i in range(len(pts) - 1):
            clipped = self.clip_segment(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
            if clipped is None:
                if cur:
                    segs.append(cur)
                    cur = []
            else:
                ax, ay, bx, by = clipped
                if not cur:
                    cur = [(ax, ay), (bx, by)]
                else:
                    if abs(cur[-1][0] - ax) < 0.05 and abs(cur[-1][1] - ay) < 0.05:
                        cur.append((bx, by))
                    else:
                        segs.append(cur)
                        cur = [(ax, ay), (bx, by)]
        if cur:
            segs.append(cur)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        so = f' stroke-opacity="{alpha:.3f}"' if alpha < 1.0 else ""
        for seg in segs:
            d = "M " + " L ".join(f"{px:.2f},{py:.2f}" for px, py in seg)
            getattr(self, f"{layer}_elems").append(
                f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw:.2f}" stroke-linecap="round" stroke-linejoin="round"{da}{so}/>'
            )

    def band(self, xs, y_lows, y_highs, fill=BLUE, alpha=0.15):
        px = [self.sx(x) for x in xs]
        pyh = [max(self.ax_y, min(self.ax_y + self.ax_h, self.sy(y))) for y in y_highs]
        pyl = [max(self.ax_y, min(self.ax_y + self.ax_h, self.sy(y))) for y in y_lows]
        pts = list(zip(px, pyh)) + list(reversed(list(zip(px, pyl))))
        d = "M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in pts) + " Z"
        self.bg_elems.append(f'<path d="{d}" fill="{fill}" fill-opacity="{alpha:.3f}" stroke="none"/>')

    def vline(self, x, color=GRAY, sw=0.85, dash="3,2", layer="bg"):
        px = self.sx(x)
        if self._in_box_x(px):
            da = f' stroke-dasharray="{dash}"' if dash else ""
            getattr(self, f"{layer}_elems").append(
                f'<line x1="{px:.2f}" y1="{self.ax_y:.2f}" x2="{px:.2f}" y2="{self.ax_y + self.ax_h:.2f}" stroke="{color}" stroke-width="{sw:.2f}"{da}/>'
            )

    def hline(self, y, color=GRAY, sw=0.7, dash="5,2,1,2", layer="bg"):
        py = self.sy(y)
        if self._in_box_y(py):
            da = f' stroke-dasharray="{dash}"' if dash else ""
            getattr(self, f"{layer}_elems").append(
                f'<line x1="{self.ax_x:.2f}" y1="{py:.2f}" x2="{self.ax_x + self.ax_w:.2f}" y2="{py:.2f}" stroke="{color}" stroke-width="{sw:.2f}"{da}/>'
            )

    def marker(self, x, y, shape="o", r=2.2, fill=PURPLE, stroke="none", sw=0.8, fill_opacity=1.0, data_coords=True, layer="data"):
        px, py = (self.sx(x), self.sy(y)) if data_coords else (x, y)
        if data_coords and not (self._in_box_x(px) and self._in_box_y(py)):
            return
        fo = f' fill-opacity="{fill_opacity:.3f}"' if fill_opacity < 1.0 else ""
        st = f' stroke="{stroke}" stroke-width="{sw:.2f}"' if stroke != "none" else ""
        if shape == "o":
            s = f'<circle cx="{px:.2f}" cy="{py:.2f}" r="{r:.2f}" fill="{fill}"{fo}{st}/>'
        elif shape == "s":
            d = r * 1.75
            s = f'<rect x="{px - d/2:.2f}" y="{py - d/2:.2f}" width="{d:.2f}" height="{d:.2f}" fill="{fill}"{fo}{st}/>'
        elif shape == "D":
            d = r * 1.25
            pts = f"{px:.2f},{py-d:.2f} {px+d:.2f},{py:.2f} {px:.2f},{py+d:.2f} {px-d:.2f},{py:.2f}"
            s = f'<polygon points="{pts}" fill="{fill}"{fo}{st}/>'
        elif shape == "*":
            # crisp 5-point star
            coords = []
            ro, ri = r * 1.45, r * 0.62
            for k in range(10):
                ang = -math.pi / 2 + k * math.pi / 5
                rad = ro if k % 2 == 0 else ri
                coords.append(f"{px + rad*math.cos(ang):.2f},{py + rad*math.sin(ang):.2f}")
            s = f'<polygon points="{" ".join(coords)}" fill="{fill}"{fo}{st}/>'
        else:
            s = f'<circle cx="{px:.2f}" cy="{py:.2f}" r="{r:.2f}" fill="{fill}"{fo}{st}/>'
        getattr(self, f"{layer}_elems").append(s)

    def errorbar_up(self, x, y, y_upper, color=PURPLE, sw=0.7, cap=1.8):
        px, py0, py1 = self.sx(x), self.sy(y), max(self.ax_y, self.sy(y_upper))
        if not self._in_box_x(px):
            return
        self.data_elems.append(
            f'<line x1="{px:.2f}" y1="{py0:.2f}" x2="{px:.2f}" y2="{py1:.2f}" stroke="{color}" stroke-width="{sw:.2f}"/>'
        )
        self.data_elems.append(
            f'<line x1="{px-cap:.2f}" y1="{py1:.2f}" x2="{px+cap:.2f}" y2="{py1:.2f}" stroke="{color}" stroke-width="{sw:.2f}"/>'
        )

    def text(self, x, y, body_xml, size=7.5, color=INK, anchor="start", weight="normal", style="normal", rotate=None, data_coords=False, layer="fg"):
        px, py = (self.sx(x), self.sy(y)) if data_coords else (x, y)
        rot = f' transform="rotate({rotate},{px:.2f},{py:.2f})"' if rotate is not None else ""
        wt = f' font-weight="{weight}"' if weight != "normal" else ""
        fs = f' font-style="{style}"' if style != "normal" else ""
        getattr(self, f"{layer}_elems").append(
            f'<text x="{px:.2f}" y="{py:.2f}" font-family="Arial, Helvetica, sans-serif" font-size="{size}" fill="{color}" text-anchor="{anchor}"{wt}{fs}{rot}>{body_xml}</text>'
        )

    def draw_box_and_ticks(self, xticks=None, yticks=None, xticklabels=None, yticklabels=None,
                           xminor=None, yminor=None, xlabel=None, ylabel=None, title=None,
                           xlabel_pad=18, ylabel_pad=28, right_ticks=True):
        # White plot background + crisp box frame
        self.bg_elems.insert(0, f'<rect x="{self.ax_x:.2f}" y="{self.ax_y:.2f}" width="{self.ax_w:.2f}" height="{self.ax_h:.2f}" fill="white" stroke="none"/>')
        self.fg_elems.append(
            f'<rect x="{self.ax_x:.2f}" y="{self.ax_y:.2f}" width="{self.ax_w:.2f}" height="{self.ax_h:.2f}" fill="none" stroke="{INK}" stroke-width="0.65"/>'
        )
        t_maj, t_min = 2.7, 1.5
        if xticks is not None:
            for idx, v in enumerate(xticks):
                px = self.sx(v)
                self.fg_elems.append(f'<line x1="{px:.2f}" y1="{self.ax_y + self.ax_h:.2f}" x2="{px:.2f}" y2="{self.ax_y + self.ax_h - t_maj:.2f}" stroke="{INK}" stroke-width="0.65"/>')
                self.fg_elems.append(f'<line x1="{px:.2f}" y1="{self.ax_y:.2f}" x2="{px:.2f}" y2="{self.ax_y + t_maj:.2f}" stroke="{INK}" stroke-width="0.65"/>')
                lbl = xticklabels[idx] if xticklabels is not None else f"{v:g}"
                if lbl != "":
                    self.text(px, self.ax_y + self.ax_h + 8.5, lbl, size=7, anchor="middle")
        if xminor is not None:
            for v in xminor:
                px = self.sx(v)
                if self.ax_x + 0.5 < px < self.ax_x + self.ax_w - 0.5:
                    self.fg_elems.append(f'<line x1="{px:.2f}" y1="{self.ax_y + self.ax_h:.2f}" x2="{px:.2f}" y2="{self.ax_y + self.ax_h - t_min:.2f}" stroke="{INK}" stroke-width="0.5"/>')
                    self.fg_elems.append(f'<line x1="{px:.2f}" y1="{self.ax_y:.2f}" x2="{px:.2f}" y2="{self.ax_y + t_min:.2f}" stroke="{INK}" stroke-width="0.5"/>')
        if yticks is not None:
            for idx, v in enumerate(yticks):
                py = self.sy(v)
                self.fg_elems.append(f'<line x1="{self.ax_x:.2f}" y1="{py:.2f}" x2="{self.ax_x + t_maj:.2f}" y2="{py:.2f}" stroke="{INK}" stroke-width="0.65"/>')
                if right_ticks:
                    self.fg_elems.append(f'<line x1="{self.ax_x + self.ax_w:.2f}" y1="{py:.2f}" x2="{self.ax_x + self.ax_w - t_maj:.2f}" y2="{py:.2f}" stroke="{INK}" stroke-width="0.65"/>')
                lbl = yticklabels[idx] if yticklabels is not None else f"{v:g}"
                if lbl != "":
                    self.text(self.ax_x - 3.5, py + 2.4, lbl, size=7, anchor="end")
        if yminor is not None:
            for v in yminor:
                py = self.sy(v)
                if self.ax_y + 0.5 < py < self.ax_y + self.ax_h - 0.5:
                    self.fg_elems.append(f'<line x1="{self.ax_x:.2f}" y1="{py:.2f}" x2="{self.ax_x + t_min:.2f}" y2="{py:.2f}" stroke="{INK}" stroke-width="0.5"/>')
                    self.fg_elems.append(f'<line x1="{self.ax_x + self.ax_w:.2f}" y1="{py:.2f}" x2="{self.ax_x + self.ax_w - t_min:.2f}" y2="{py:.2f}" stroke="{INK}" stroke-width="0.5"/>')
        if xlabel:
            self.text(self.ax_x + self.ax_w / 2, self.ax_y + self.ax_h + xlabel_pad, xlabel, size=8.5, anchor="middle")
        if ylabel:
            cx, cy = self.ax_x - ylabel_pad, self.ax_y + self.ax_h / 2
            self.text(cx, cy, ylabel, size=8.5, anchor="middle", rotate=-90)
        if title:
            self.text(self.ax_x, self.ax_y - 5.5, title, size=8.2, anchor="start")

    def hat_glyph(self, x, y, base_char, sub=None, size=8.5, color=INK):
        """Render character with crisp vector circumflex & optional subscript."""
        pass

    def render(self):
        return "\n".join(self.bg_elems + self.data_elems + self.fg_elems)


def math_it(txt):
    return f'<tspan font-style="italic">{esc(txt)}</tspan>'


def sub(txt):
    return f'<tspan dy="2.1" font-size="68%">{esc(txt)}</tspan><tspan dy="-2.1">&#x200B;</tspan>'


def sup(txt):
    return f'<tspan dy="-2.7" font-size="68%">{esc(txt)}</tspan><tspan dy="2.7">&#x200B;</tspan>'


def hat_path(cx, top_y, half_w=2.4, h=1.8, color=INK, sw=0.65):
    return f'<path d="M {cx-half_w:.2f},{top_y:.2f} L {cx:.2f},{top_y-h:.2f} L {cx+half_w:.2f},{top_y:.2f}" fill="none" stroke="{color}" stroke-width="{sw:.2f}" stroke-linecap="round" stroke-linejoin="round"/>'


def write_svg(path, w, h, inner_xml):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    svg = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.2f}pt" height="{h:.2f}pt" viewBox="0 0 {w:.2f} {h:.2f}">\n'
        f'<rect x="0" y="0" width="{w:.2f}" height="{h:.2f}" fill="white"/>\n'
        f'{inner_xml}\n'
        f'</svg>\n'
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)


def save_figure_bundle(fig_name, W, H, panel_specs, extra_elems=None):
    """Save composite SVG and letter-free individual panel SVGs + PANELS.json."""
    fig_dir = os.path.join(OUT, fig_name)
    panels_dir = os.path.join(fig_dir, "panels")
    os.makedirs(panels_dir, exist_ok=True)

    # Composite with bold letters
    comp_parts = []
    panels_meta = []
    for spec in panel_specs:
        letter = spec["letter"]
        canvas = spec["canvas"]
        extra_p = spec.get("extra", [])
        inner = canvas.render() + ("\n" + "\n".join(extra_p) if extra_p else "")
        comp_parts.append(inner)
        # Letter top-left of panel axes
        lx = canvas.ax_x - spec.get("letter_dx", 24)
        ly = canvas.ax_y - spec.get("letter_dy", 5.5)
        comp_parts.append(
            f'<text x="{lx:.2f}" y="{ly:.2f}" font-family="Arial, Helvetica, sans-serif" font-size="10.5" font-weight="bold" fill="{INK}">{letter}</text>'
        )

        # Individual panel SVG (crop tightly around axes + margins, NO panel letter)
        mL, mR, mT, mB = spec.get("crop_margins", (36, 10, 16, 26))
        px0 = canvas.ax_x - mL
        py0 = canvas.ax_y - mT
        pw = canvas.ax_w + mL + mR
        ph = canvas.ax_h + mT + mB
        p_svg = os.path.join(panels_dir, f"{fig_name}_{letter}.svg")
        shifted = f'<g transform="translate({-px0:.2f},{-py0:.2f})">\n{inner}\n</g>'
        write_svg(p_svg, pw, ph, shifted)
        panels_meta.append({
            "panel": letter,
            "file": f"{fig_name}_{letter}",
            "width_pt": round(pw, 2),
            "height_pt": round(ph, 2),
        })

    if extra_elems:
        comp_parts.extend(extra_elems)

    comp_inner = "\n".join(comp_parts)
    write_svg(os.path.join(OUT, f"{fig_name}.svg"), W, H, comp_inner)
    write_svg(os.path.join(fig_dir, f"{fig_name}.svg"), W, H, comp_inner)
    with open(os.path.join(panels_dir, "PANELS.json"), "w", encoding="utf-8") as f:
        json.dump({"figure": fig_name, "width_pt": W, "height_pt": H, "panels": panels_meta}, f, indent=2)
    print(f"Generated {fig_name} ({W}x{H}pt, {len(panel_specs)} panels)")


# ==============================================================================
# FIGURE S1: Cross-domain & saturating reaction paths beyond the homogeneous fold
# ==============================================================================
def build_s1():
    W, H = 528.0, 166.0
    aw, ah = 128.0, 104.0
    xs = [38.0, 212.0, 386.0]
    ay = 24.0
    specs_cfg = [
        ("a", "cooperation.csv", "Saturating cooperation", f"Mortality {math_it('θ')}", "Population density",
         (0.18, 1.18), (0.0, 9.9), False, 0.890063, 1.0,
         [0.2, 0.4, 0.6, 0.8, 1.0], [0, 2, 4, 6, 8], True),
        ("b", "excitable.csv", "FitzHugh–Nagumo", f"Drive {math_it('I')}", "Membrane potential",
         (0.01, -0.31), (-1.78, 1.52), True, -0.216794, -0.235702,
         [0.0, -0.1, -0.2, -0.3], [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5], False),
        ("c", "infection.csv", "Saturated-treatment SIS", f"Treatment {math_it('r')}", "Infected density",
         (0.4, 4.1), (-0.03, 1.28), False, 1.903877, 3.456818,
         [1, 2, 3, 4], [0.0, 0.3, 0.6, 0.9, 1.2], False),
    ]
    panel_specs = []
    for idx, (ltr, fn, title, xlab, ylab, xlim, ylim, invx, onset, fold, xt, yt, has_leg) in enumerate(specs_cfg):
        c = PanelCanvas(xs[idx], ay, aw, ah, xlim, ylim, invert_x=invx)
        rr = read_csv(f"data/supplementary/cross_model/{fn}")
        p = [float(r["parameter"]) for r in rr]
        lo = [float(r["patch_min"]) for r in rr]
        hi = [float(r["patch_max"]) for r in rr]
        # thin step curve cleanly (keep jumps & endpoints)
        step = max(1, len(p) // 320)
        idxs = sorted(set(list(range(0, len(p), step)) + [len(p) - 1]))
        # include any sudden jump indices
        for k in range(1, len(p)):
            if abs(hi[k] - hi[k - 1]) > 0.03 or abs(lo[k] - lo[k - 1]) > 0.03:
                idxs.extend([k - 1, k])
        idxs = sorted(set(idxs))
        ps = [p[k] for k in idxs]
        los = [lo[k] for k in idxs]
        his = [hi[k] for k in idxs]
        c.band(ps, los, his, fill=BLUE, alpha=0.16)
        c.polyline(ps, his, color=BLUE, sw=1.15)
        c.polyline(ps, los, color=BLUE, sw=1.15)
        c.vline(onset, color=INK, sw=0.95, dash="1.2,2.0", layer="fg")
        c.vline(fold, color=ORANGE, sw=1.05, dash="3.5,2.2", layer="fg")
        c.draw_box_and_ticks(xticks=xt, yticks=yt, xlabel=xlab, ylabel=ylab, title=title, xlabel_pad=19, ylabel_pad=25)
        if has_leg:
            lx0, ly0 = xs[idx] + 24, ay + 6
            c.rect(lx0, ly0, 62, 23, fill="white", fill_opacity=0.92, stroke="none", layer="fg")
            c.fg_elems.append(f'<line x1="{lx0+3:.2f}" y1="{ly0+7:.2f}" x2="{lx0+15:.2f}" y2="{ly0+7:.2f}" stroke="{INK}" stroke-width="1.0" stroke-dasharray="1.2,2.0"/>')
            c.text(lx0 + 18, ly0 + 9.3, "Linear onset", size=6.5, color=INK)
            c.fg_elems.append(f'<line x1="{lx0+3:.2f}" y1="{ly0+17:.2f}" x2="{lx0+15:.2f}" y2="{ly0+17:.2f}" stroke="{ORANGE}" stroke-width="1.05" stroke-dasharray="3.5,2.2"/>')
            c.text(lx0 + 18, ly0 + 19.3, "Homog. fold", size=6.5, color=INK)
        panel_specs.append({
            "letter": ltr,
            "canvas": c,
            "letter_dx": 28,
            "crop_margins": (35, 8, 16, 26),
        })
    save_figure_bundle("Figure_S1", W, H, panel_specs)


# ==============================================================================
# FIGURE S2: Independent validation of the single-source capacity approximation
# ==============================================================================
def build_s2():
    W, H = 528.0, 178.0
    aw, ah = 122.0, 108.0
    xs = [40.0, 214.0, 392.0]
    ay = 18.0

    rows = read_csv("data/supplementary/capacity_audit/PAIRED_FOLDS.csv")
    extra = read_json("data/supplementary/capacity_audit/OUT_OF_COHORT.json")
    exp_data = read_json("data/derived/manuscript_theory/FULL_FOLD_EXPANSION_CHECK.json")

    # Panel a: 376 paired folds
    ca = PanelCanvas(xs[0], ay, aw, ah, (0.92, 2.82), (0.92, 2.82))
    ca.polyline([0.92, 2.82], [0.92, 2.82], color=INK, sw=0.8)
    for r in rows:
        ca.marker(float(r["theta_fold"]), float(r["capacity"]), shape="o", r=1.55, fill=PURPLE, fill_opacity=0.45)
    for ex, col, mk in zip(extra, [TEAL, CRIMSON], ["D", "s"]):
        ca.marker(ex["theta_fold"], ex["capacity"], shape=mk, r=2.7, fill="white", stroke=col, sw=1.0)
    ca.text(xs[0] + 6, ay + 13, "376 folds · 97 networks", size=6.8, color=INK)
    ca.text(xs[0] + 6, ay + 23, "Median err. 0.080%", size=6.8, color=PURPLE)
    ca.draw_box_and_ticks(
        xticks=[1.0, 1.5, 2.0, 2.5], xticklabels=["1.0", "1.5", "2.0", "2.5"],
        yticks=[1.0, 1.5, 2.0, 2.5], yticklabels=["1.0", "1.5", "2.0", "2.5"],
        xlabel=f"Persistence limit {math_it('θ')}{sub('end')}{sup('branch')}",
        ylabel=f"Survival capacity {math_it('κ')}{sub('c')}",
        xlabel_pad=19, ylabel_pad=24,
    )
    # Vector circumflex over italic κ in y-axis label of panel a (vertical text, rotated -90 around xs[0]-24, ay+ah/2)
    # Add crisp circumflex directly in panel a label or draw a clean legend-free vector hat next to κ:
    # Actually place explicit circumflex in panel a y-axis label coordinates carefully? Better: use U+0302 ONLY after checking, OR draw vector circumflex in composite/panel!
    #Wait: let's check exact rotated coordinate for hat over κ in "Predicted capacity κ_c":
    # Center of label is (xs[0]-24, ay+ah/2). Text ~18 chars; κ is near +32pt up (since rotated -90, rightwards in text = upwards -y).
    # Even simpler and zero-alignment-risk: put κ̂ only inside axis titles via two lines or clean Unicode κ̂? Let's verify how Illustrator renders κ̂ in Step 3!

    # Panel b: Signed error vs peripheral production share
    cb = PanelCanvas(xs[1], ay, aw, ah, (-1.0, 36.0), (-2.15, 2.15))
    cb.hline(0.0, color=GRAY, sw=0.7, dash="4,2")
    for r in rows:
        cb.marker(100.0 * float(r["peripheral_production_fraction"]), float(r["signed_error_percent"]), shape="o", r=1.55, fill=PURPLE, fill_opacity=0.45)
    for ex, col, mk in zip(extra, [TEAL, CRIMSON], ["D", "s"]):
        cb.marker(100.0 * ex["peripheral_production_fraction"], ex["signed_error_percent"], shape=mk, r=2.7, fill="white", stroke=col, sw=1.0)
    cb.text(xs[1] + aw - 5, ay + 13, f"{math_it('r')}{sub('s')} = 0.938", size=7.0, color=PURPLE, anchor="end")
    cb.draw_box_and_ticks(
        xticks=[0, 10, 20, 30], yticks=[-2, -1, 0, 1, 2],
        xlabel="Peripheral production share (%)",
        ylabel="Signed capacity error (%)",
        xlabel_pad=19, ylabel_pad=24,
    )

    # Panel c: Weak-dispersal second-order departure O(DN^2)
    cc = PanelCanvas(xs[2], ay, aw, ah, (3.6e-4, 5.3e-3), (1.5e-8, 3.0e-5), xlog=True, ylog=True)
    for case, col, mk, lbl in zip(exp_data["cases"], [PURPLE, BLUE], ["o", "s"], ["5-patch star hub", "Geom. graph (patch 34)"]):
        pts = [r for r in case["rows"] if r["DN"] > 0]
        dx = [r["DN"] for r in pts]
        err = [r["closure_fold"] - r["full_fold"] for r in pts]
        coeff = case["predicted_closure_error_coefficient"]
        tx = [dx[0] * 0.85, dx[-1] * 1.15]
        ty = [coeff * t * t for t in tx]
        cc.polyline(tx, ty, color=col, sw=1.15)
        for xv, yv in zip(dx, err):
            cc.marker(xv, yv, shape=mk, r=2.3, fill="white", stroke=col, sw=0.95)
    # Legend top-left inside panel c
    lx, ly = xs[2] + 6, ay + 6
    cc.rect(lx, ly, 86, 24, fill="white", fill_opacity=0.92, stroke="none", layer="fg")
    cc.marker(lx + 7, ly + 7, shape="o", r=2.1, fill="white", stroke=PURPLE, sw=0.95, data_coords=False, layer="fg")
    cc.text(lx + 14, ly + 9.3, "5-patch star hub", size=6.4, color=INK)
    cc.marker(lx + 7, ly + 17, shape="s", r=2.1, fill="white", stroke=BLUE, sw=0.95, data_coords=False, layer="fg")
    cc.text(lx + 14, ly + 19.3, "Geom. graph (patch 34)", size=6.4, color=INK)
    cc.text(xs[2] + aw - 5, ay + ah - 6, f"∝ {math_it('D')}{sub('N')}{sup('2')}", size=7.5, color=INK, anchor="end")
    cc.draw_box_and_ticks(
        xticks=[1e-3], xticklabels=[f"10{sup('−3')}"],
        xminor=[4e-4, 5e-4, 6e-4, 8e-4, 2e-3, 3e-3, 4e-3],
        yticks=[1e-7, 1e-6, 1e-5], yticklabels=[f"10{sup('−7')}", f"10{sup('−6')}", f"10{sup('−5')}"],
        yminor=[2e-8, 4e-8, 6e-8, 8e-8, 2e-7, 4e-7, 6e-7, 8e-7, 2e-6, 4e-6, 6e-6, 8e-6, 2e-5],
        xlabel=f"Population dispersal {math_it('D')}{sub('N')}",
        ylabel=f"Capacity difference {math_it('κ')}{sub('c')} − {math_it('θ')}{sub('end,c')}{sup('branch')}",
        xlabel_pad=19, ylabel_pad=27,
    )

    # Shared bottom legend for panels a & b
    leg_y = H - 12.0
    extra_comp = []
    items = [
        (78, "o", PURPLE, PURPLE, "97-network cohort"),
        (182, "D", "white", TEAL, f"Path (10), {math_it('D')}{sub('N')} = 0.4"),
        (264, "s", "white", CRIMSON, f"Star (4), {math_it('D')}{sub('N')} = 0.36"),
    ]
    for ix, mk, fill, strk, txt in items:
        tmp = PanelCanvas(0, 0, W, H, (0, W), (0, H))
        tmp.marker(ix, leg_y, shape=mk, r=2.2 if mk != "o" else 1.8, fill=fill, stroke=strk, sw=0.95, data_coords=False)
        extra_comp.extend(tmp.data_elems)
        extra_comp.append(f'<text x="{ix+7:.2f}" y="{leg_y+2.4:.2f}" font-family="Arial, Helvetica, sans-serif" font-size="6.8" fill="{INK}">{txt}</text>')

    # Use clean hat labels with U+0302 replaced by clean text 'Predicted capacity' (matches panel b 'Signed capacity error') OR vector hat:
    # Let's draw a tiny crisp vector hat right above κ in Panel a and Panel c!
    # Wait: let's check rotated κ positions numerically and verify visually in the PNG right after export!
    # Panel a ylabel center: (xs[0]-24, ay+ah/2 = 72). Let's keep text as "κ̂_c" using combining U+0302 ONLY if Illustrator likes it, or test in PNG!
    # Wait: let's patch ca/cc labels to use \u03ba\u0302 right now cleanly:
    kappa_hat = "\u03ba\u0302"
    ca_y_old = f"Survival capacity {math_it('κ')}{sub('c')}"
    ca_y_new = f"Survival capacity {math_it(kappa_hat)}{sub('c')}"
    cc_y_old = f"Capacity difference {math_it('κ')}{sub('c')} − {math_it('θ')}{sub('end,c')}{sup('branch')}"
    cc_y_new = f"Capacity difference {math_it(kappa_hat)}{sub('c')} − {math_it('θ')}{sub('end,c')}{sup('branch')}"
    ca.fg_elems = [s.replace(ca_y_old, ca_y_new) for s in ca.fg_elems]
    cc.fg_elems = [s.replace(cc_y_old, cc_y_new) for s in cc.fg_elems]

    panel_specs = [
        {"letter": "a", "canvas": ca, "letter_dx": 29, "crop_margins": (36, 8, 14, 28)},
        {"letter": "b", "canvas": cb, "letter_dx": 29, "crop_margins": (36, 8, 14, 28)},
        {"letter": "c", "canvas": cc, "letter_dx": 31, "crop_margins": (38, 10, 14, 28)},
    ]
    save_figure_bundle("Figure_S2", W, H, panel_specs, extra_elems=extra_comp)


# ==============================================================================
# FIGURE S3: Cross-model Morse universality & controlled ingredient ablations
# ==============================================================================
def build_s3():
    W, H = 532.0, 326.0
    aw, ah = 186.0, 110.0
    col_x = [48.0, 304.0]
    row_y = [22.0, 178.0]

    dat = read_json("data/derived/manuscript_theory/MORSE_UNIVERSALITY_ABLATIONS.json")

    # Panel a: 4-model collapsed P_hub(D_N / D_A)
    ca = PanelCanvas(col_x[0], row_y[0], aw, ah, (0.865, 1.175), (-0.06, 1.09))
    ca.vline(1.0, color=INK, sw=0.85, dash="3,2", layer="bg")
    ca.text(ca.sx(1.004), ca.sy(0.32), f"{math_it('D')}{sub('N')} = {math_it('D')}{sub('A')}", size=6.6, color=GRAY)
    model_specs = [
        ("quadratic", f"Quadratic ({math_it('D')}{sub('A')} = 0.131)", PURPLE, "o", None, 2.3),
        ("sat_per_capita", f"Sat. per-capita ({math_it('D')}{sub('A')} = 0.072)", TEAL, "s", None, 2.1),
        ("sat_total", f"Sat. total ({math_it('D')}{sub('A')} = 0.042)", ORANGE, "D", "3,1.8", 2.0),
        ("two_field_sis", f"Two-field SIS ({math_it('D')}{sub('I,A')} = 0.108)", BLUE, "*", None, 2.5),
    ]
    by_name = {m["name"]: m for m in dat["models"]}
    for key, lbl, col, mk, dsh, r_mk in model_specs:
        pts = by_name[key]["collapse_curve"]
        xs = [p["ratio"] for p in pts]
        ys = [p["P_hub"] for p in pts]
        ca.polyline(xs, ys, color=col, sw=1.15, dash=dsh)
        for rx, py in zip(xs, ys):
            ca.marker(rx, py, shape=mk, r=r_mk, fill="white", stroke=col, sw=0.9)

    lx, ly = col_x[0] + aw - 99, row_y[0] + 6
    ca.rect(lx, ly, 95, 45, fill="white", fill_opacity=0.92, stroke="none", layer="fg")
    for idx, (key, lbl, col, mk, dsh, r_mk) in enumerate(model_specs):
        yy = ly + 7 + idx * 10.2
        da_attr = f' stroke-dasharray="{dsh}"' if dsh else ""
        ca.fg_elems.append(f'<line x1="{lx+4:.2f}" y1="{yy:.2f}" x2="{lx+16:.2f}" y2="{yy:.2f}" stroke="{col}" stroke-width="1.15"{da_attr}/>')
        ca.marker(lx + 10, yy, shape=mk, r=min(r_mk, 2.1), fill="white", stroke=col, sw=0.85, data_coords=False, layer="fg")
        ca.text(lx + 20, yy + 2.3, lbl, size=6.0)

    ca.draw_box_and_ticks(
        xticks=[0.90, 0.95, 1.00, 1.05, 1.10, 1.15],
        xticklabels=["0.90", "0.95", "1.00", "1.05", "1.10", "1.15"],
        yticks=[0.0, 0.25, 0.50, 0.75, 1.00],
        yticklabels=["0.0", "0.25", "0.50", "0.75", "1.0"],
        xlabel=f"Normalized dispersal {math_it('D')}{sub('N')} / {math_it('D')}{sub('A')}",
        ylabel=f"Hub selection {math_it('P')}{sub('hub')}",
        title="Cross-model Morse reconnection",
        xlabel_pad=19, ylabel_pad=28,
    )

    # Panel b: Ablation 1 - Degree-normalized emigration gamma: 0 -> 1
    cb = PanelCanvas(col_x[1], row_y[0], aw, ah, (-0.03, 1.03), (0.0, 0.415))
    a1_curve = dat["ablation1_degree_norm"]["curve"]
    cb.vspan(0.910, 1.03, fill=PALE_PURPLE, alpha=0.55)
    cb.text(cb.sx(0.97), cb.sy(0.035), "unst.", size=6.0, color=CRIMSON, anchor="middle")
    cb.hline(1.0 / 3.0, color=INK, sw=0.8, dash="1.5,2.2")
    cb.text(cb.sx(0.84), cb.sy(1.0 / 3.0 + 0.012), f"{math_it('D')}{sub('T')} = 1/3", size=6.3, color=INK, anchor="end")

    st_pts = [p for p in a1_curve if p["max_other_Re"] < 0]
    un_pts = [p for p in a1_curve if p["max_other_Re"] >= 0]
    if st_pts and un_pts:
        un_pts = [st_pts[-1]] + un_pts
    cb.polyline([p["gamma"] for p in st_pts], [p["D_A"] for p in st_pts], color=PURPLE, sw=1.45)
    cb.polyline([p["gamma"] for p in un_pts], [p["D_A"] for p in un_pts], color=CRIMSON, sw=1.35, dash="3.0,1.8")
    dc_pts = [p for p in a1_curve if p["D_C"] > 0]
    cb.polyline([p["gamma"] for p in dc_pts], [p["D_C"] for p in dc_pts], color=TEAL, sw=1.25, dash="3.5,2.0")

    for fc in dat["ablation1_degree_norm"]["forward_checks"]:
        gv = fc["gamma"]
        cb.polyline([gv, gv], [fc["DN_lo"], fc["DN_hi"]], color=PURPLE, sw=1.0)
        cb.marker(gv, fc["D_A"], shape="o", r=2.0, fill="white", stroke=PURPLE, sw=0.9)

    lx, ly = col_x[1] + 5, row_y[0] + 6
    cb.rect(lx, ly, 86, 44, fill="white", fill_opacity=0.92, stroke="none", layer="fg")
    cb.fg_elems.append(f'<line x1="{lx+4:.2f}" y1="{ly+7:.2f}" x2="{lx+16:.2f}" y2="{ly+7:.2f}" stroke="{PURPLE}" stroke-width="1.45"/>')
    cb.text(lx + 19, ly + 9.3, f"{math_it('D')}{sub('A')} (stable)", size=6.1)
    cb.fg_elems.append(f'<line x1="{lx+4:.2f}" y1="{ly+17:.2f}" x2="{lx+16:.2f}" y2="{ly+17:.2f}" stroke="{CRIMSON}" stroke-width="1.35" stroke-dasharray="3.0,1.8"/>')
    cb.text(lx + 19, ly + 19.3, f"{math_it('D')}{sub('A')} (trans. unst.)", size=6.1)
    cb.fg_elems.append(f'<line x1="{lx+4:.2f}" y1="{ly+27:.2f}" x2="{lx+16:.2f}" y2="{ly+27:.2f}" stroke="{TEAL}" stroke-width="1.25" stroke-dasharray="3.5,2.0"/>')
    cb.text(lx + 19, ly + 29.3, f"{math_it('D')}{sub('C')} (hub–leaf)", size=6.1)
    cb.marker(lx + 10, ly + 37, shape="o", r=1.9, fill="white", stroke=PURPLE, sw=0.9, data_coords=False, layer="fg")
    cb.text(lx + 19, ly + 39.3, "Forward bracket", size=6.1)

    cb.draw_box_and_ticks(
        xticks=[0.0, 0.25, 0.50, 0.75, 1.00], xticklabels=["0", "0.25", "0.50", "0.75", "1"],
        yticks=[0.0, 0.1, 0.2, 0.3, 0.4], yticklabels=["0.0", "0.1", "0.2", "0.3", "0.4"],
        xlabel=f"Degree normalization {math_it('γ')}",
        ylabel=f"Threshold dispersal",
        title="Ablation 1: emigration asymmetry",
        xlabel_pad=19, ylabel_pad=26,
    )

    # Panel c: Ablation 2 - Degree heterogeneity (Delta k: 3 -> 0)
    cc = PanelCanvas(col_x[0], row_y[1], aw, ah, (-0.08, 3.12), (0.0, 0.185), invert_x=True)
    a2 = dat["ablation2_homogenize_graph"]
    cc.polyline([p["dk"] for p in a2], [p["D_A"] for p in a2], color=PURPLE, sw=1.45)
    dc2 = [p for p in a2 if p["D_C"] > 0]
    cc.polyline([p["dk"] for p in dc2], [p["D_C"] for p in dc2], color=TEAL, sw=1.25, dash="3.5,2.0")
    cc.marker(0.0, 0.070382, shape="o", r=2.2, fill="white", stroke=CRIMSON, sw=0.95)
    # Margin = -max_other_Re in [0, 0.09] mapped to left ylim [0, 0.185] via * 2.0
    cc.polyline([p["dk"] for p in a2], [-2.0 * p["max_other_Re"] for p in a2], color=ORANGE, sw=1.25)

    lx, ly = col_x[0] + aw - 84, row_y[1] + 6
    cc.rect(lx, ly, 80, 34, fill="white", fill_opacity=0.92, stroke="none", layer="fg")
    cc.fg_elems.append(f'<line x1="{lx+4:.2f}" y1="{ly+7:.2f}" x2="{lx+16:.2f}" y2="{ly+7:.2f}" stroke="{PURPLE}" stroke-width="1.45"/>')
    cc.text(lx + 19, ly + 9.3, f"{math_it('D')}{sub('A')} (Morse)", size=6.1)
    cc.fg_elems.append(f'<line x1="{lx+4:.2f}" y1="{ly+17:.2f}" x2="{lx+16:.2f}" y2="{ly+17:.2f}" stroke="{TEAL}" stroke-width="1.25" stroke-dasharray="3.5,2.0"/>')
    cc.text(lx + 19, ly + 19.3, f"{math_it('D')}{sub('C')} (hub–leaf)", size=6.1)
    cc.fg_elems.append(f'<line x1="{lx+4:.2f}" y1="{ly+27:.2f}" x2="{lx+16:.2f}" y2="{ly+27:.2f}" stroke="{ORANGE}" stroke-width="1.25"/>')
    cc.text(lx + 19, ly + 29.3, "Stability margin", size=6.1, color=ORANGE)

    cc.draw_box_and_ticks(
        xticks=[3.0, 2.0, 1.0, 0.0], xticklabels=["3", "2", "1", "0"],
        yticks=[0.0, 0.05, 0.10, 0.15], yticklabels=["0.00", "0.05", "0.10", "0.15"],
        xlabel=f"Degree contrast {math_it('Δk')} = 3(1−{math_it('w')})",
        ylabel="Threshold dispersal",
        title=f"Ablation 2: degree heterogeneity ({math_it('S')}{sub('5')}→{math_it('K')}{sub('5')})",
        xlabel_pad=19, ylabel_pad=29, right_ticks=False,
    )
    # Right y-axis ticks & label in orange for stability margin -max Re lambda_other
    cc_extra = []
    rx = col_x[0] + aw
    for mv, mlbl in [(0.0, "0"), (0.04, "0.04"), (0.08, "0.08")]:
        py = cc.sy(2.0 * mv)
        cc_extra.append(f'<line x1="{rx:.2f}" y1="{py:.2f}" x2="{rx - 2.7:.2f}" y2="{py:.2f}" stroke="{ORANGE}" stroke-width="0.65"/>')
        cc_extra.append(f'<text x="{rx + 3.0:.2f}" y="{py + 2.3:.2f}" font-family="Arial, Helvetica, sans-serif" font-size="6.8" fill="{ORANGE}">{mlbl}</text>')
    cc_extra.append(
        f'<text x="{rx + 25.0:.2f}" y="{row_y[1] + ah/2:.2f}" font-family="Arial, Helvetica, sans-serif" font-size="7.5" fill="{ORANGE}" text-anchor="middle" transform="rotate(-90,{rx+25.0:.2f},{row_y[1]+ah/2:.2f})">Margin −max Re {math_it("λ")}{sub("other")}</text>'
    )

    # Panel d: Ablation 3 - Local fold barrier removal alpha: 0 -> 1
    cd = PanelCanvas(col_x[1], row_y[1], aw, ah, (-0.02, 0.96), (0.0, 0.36))
    a3 = [p for p in dat["ablation3_fold_barrier"] if p["alpha"] <= 0.923]
    cd.vspan(0.755, 0.96, fill=PALE_PURPLE, alpha=0.55)
    cd.polyline([p["alpha"] for p in a3], [p["D_T"] for p in a3], color=BLUE, sw=1.35)
    dc3 = [p for p in a3 if p["D_C"] > 0]
    cd.polyline([p["alpha"] for p in dc3], [p["D_C"] for p in dc3], color=TEAL, sw=1.2, dash="3.5,2.0")
    st3 = [p for p in a3 if p["max_other_Re"] < 0]
    un3 = [p for p in a3 if p["max_other_Re"] >= 0]
    if st3 and un3:
        un3 = [st3[-1]] + un3
    cd.polyline([p["alpha"] for p in st3], [p["D_A"] for p in st3], color=PURPLE, sw=1.45)
    cd.polyline([p["alpha"] for p in un3], [p["D_A"] for p in un3], color=CRIMSON, sw=1.35, dash="3.0,1.8")
    cd.marker(0.921, 0.0700, shape="*", r=2.6, fill=CRIMSON, stroke=INK, sw=0.45)
    cd.text(cd.sx(0.90), cd.sy(0.025), f"{math_it('D')}{sub('A')}={math_it('D')}{sub('T')}", size=6.1, color=CRIMSON, anchor="end")

    lx, ly = col_x[1] + aw - 88, row_y[1] + 6
    cd.rect(lx, ly, 84, 44, fill="white", fill_opacity=0.92, stroke="none", layer="fg")
    cd.fg_elems.append(f'<line x1="{lx+4:.2f}" y1="{ly+7:.2f}" x2="{lx+16:.2f}" y2="{ly+7:.2f}" stroke="{BLUE}" stroke-width="1.35"/>')
    cd.text(lx + 19, ly + 9.3, f"{math_it('D')}{sub('T')} (Turing limit)", size=6.1)
    cd.fg_elems.append(f'<line x1="{lx+4:.2f}" y1="{ly+17:.2f}" x2="{lx+16:.2f}" y2="{ly+17:.2f}" stroke="{PURPLE}" stroke-width="1.45"/>')
    cd.text(lx + 19, ly + 19.3, f"{math_it('D')}{sub('A')} (stable)", size=6.1)
    cd.fg_elems.append(f'<line x1="{lx+4:.2f}" y1="{ly+27:.2f}" x2="{lx+16:.2f}" y2="{ly+27:.2f}" stroke="{CRIMSON}" stroke-width="1.35" stroke-dasharray="3.0,1.8"/>')
    cd.text(lx + 19, ly + 29.3, f"{math_it('D')}{sub('A')} (trans. unst.)", size=6.1)
    cd.fg_elems.append(f'<line x1="{lx+4:.2f}" y1="{ly+37:.2f}" x2="{lx+16:.2f}" y2="{ly+37:.2f}" stroke="{TEAL}" stroke-width="1.2" stroke-dasharray="3.5,2.0"/>')
    cd.text(lx + 19, ly + 39.3, f"{math_it('D')}{sub('C')} (hub–leaf)", size=6.1)

    cd.draw_box_and_ticks(
        xticks=[0.0, 0.25, 0.50, 0.75, 0.95], xticklabels=["0", "0.25", "0.50", "0.75", "0.95"],
        yticks=[0.0, 0.1, 0.2, 0.3], yticklabels=["0.0", "0.1", "0.2", "0.3"],
        xlabel=f"Linear growth {math_it('α')} (fold {math_it('N')}{sub('H')} = 1−{math_it('α')})",
        ylabel="Threshold dispersal",
        title="Ablation 3: local fold barrier",
        xlabel_pad=19, ylabel_pad=26,
    )

    panel_specs = [
        {"letter": "a", "canvas": ca, "letter_dx": 34, "crop_margins": (40, 8, 16, 26)},
        {"letter": "b", "canvas": cb, "letter_dx": 32, "crop_margins": (38, 8, 16, 26)},
        {"letter": "c", "canvas": cc, "extra": cc_extra, "letter_dx": 34, "crop_margins": (40, 34, 16, 26)},
        {"letter": "d", "canvas": cd, "letter_dx": 32, "crop_margins": (38, 8, 16, 26)},
    ]
    save_figure_bundle("Figure_S3", W, H, panel_specs)


# ==============================================================================
# FIGURE S4: Branch inaccessibility, perturbation robustness & causal removal
# ==============================================================================
def build_s4():
    W, H = 516.0, 326.0
    aw, ah = 194.0, 110.0
    col_x = [46.0, 294.0]
    row_y = [22.0, 178.0]

    intervals = read_csv("data/derived/rgg_synthesis/STABLE_INTERVALS.csv")
    metrics = read_csv("data/derived/rgg_paths/RGG_PATH_METRICS.csv")
    plan = read_json("data/supplementary/rgg_intervention/FROZEN_PLAN.json")
    outcomes = read_csv("data/supplementary/rgg_intervention/ALL_OUTCOMES.csv")
    summary = read_json("data/supplementary/rgg_intervention/SUMMARY.json")

    # Panel a: Stable intervals at D_N = 0.10
    ca = PanelCanvas(col_x[0], row_y[0], aw, ah, (1.07, 1.73), (4.6, -0.6))
    order = [(33, "A (33)", PURPLE), (3, "3", GRAY), (5, "B (5)", ORANGE), (14, "14", GRAY), (22, "22", GRAY)]
    for j, (cid, lbl, col) in enumerate(order):
        row = next(r for r in intervals if int(r["core"]) == cid)
        lo, hi = float(row["lower_theta"]), float(row["upper_theta"])
        ca.polyline([lo, hi], [j, j], color=col, sw=2.6)
        ca.marker(lo, j, shape="o", r=2.3, fill="white", stroke=col, sw=0.9)
        ca.marker(hi, j, shape="o", r=2.3, fill="white", stroke=col, sw=0.9)
    ca.vline(1.19331330, color=INK, sw=0.9, dash="3.2,2.0", layer="fg")
    ca.text(ca.sx(1.19331330) + 5, ca.sy(0.50) + 2.4, f"Multi-patch fold ({math_it('θ')} = 1.193)", size=6.5, color=INK)
    ca.draw_box_and_ticks(
        xticks=[1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7],
        yticks=list(range(5)), yticklabels=[x[1] for x in order],
        xlabel=f"Mortality {math_it('θ')}", ylabel="Localized branch",
        title=f"Stable intervals at {math_it('D')}{sub('N')} = 0.10",
        xlabel_pad=19, ylabel_pad=32,
    )

    # Panel b: Selection across perturbation amplitudes
    eps = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    counts = {}
    for dn in [0.1, 0.15]:
        counts[dn] = []
        for e in eps:
            sub_rows = [r for r in metrics if abs(float(r["DN"]) - dn) < 1e-10 and abs(float(r["epsilon"]) - e) < 1e-12]
            counts[dn].append(sum(1 for r in sub_rows if r["last_source_count"] == "1" and r["last_sources"] == "33"))
    assert counts[0.1] == [0, 0, 0, 0, 0] and counts[0.15] == [7, 6, 6, 6, 8]

    cb = PanelCanvas(col_x[1], row_y[0], aw, ah, (-0.35, 4.35), (-0.6, 10.5))
    for dn, col, mk, lbl in [(0.1, ORANGE, "o", f"{math_it('D')}{sub('N')} = 0.10"), (0.15, PURPLE, "s", f"{math_it('D')}{sub('N')} = 0.15")]:
        cb.polyline(list(range(5)), counts[dn], color=col, sw=1.2)
        for k, cnt in enumerate(counts[dn]):
            cb.marker(k, cnt, shape=mk, r=2.3, fill=col, stroke="none")
    # legend middle right
    lx, ly = col_x[1] + aw - 68, row_y[0] + 54
    cb.rect(lx, ly, 63, 24, fill="white", fill_opacity=0.92, stroke="none", layer="fg")
    cb.fg_elems.append(f'<line x1="{lx+4:.2f}" y1="{ly+7:.2f}" x2="{lx+16:.2f}" y2="{ly+7:.2f}" stroke="{ORANGE}" stroke-width="1.2"/>')
    cb.marker(lx + 10, ly + 7, shape="o", r=2.0, fill=ORANGE, data_coords=False, layer="fg")
    cb.text(lx + 20, ly + 9.4, f"{math_it('D')}{sub('N')} = 0.10", size=6.6)
    cb.fg_elems.append(f'<line x1="{lx+4:.2f}" y1="{ly+17:.2f}" x2="{lx+16:.2f}" y2="{ly+17:.2f}" stroke="{PURPLE}" stroke-width="1.2"/>')
    cb.marker(lx + 10, ly + 17, shape="s", r=2.0, fill=PURPLE, data_coords=False, layer="fg")
    cb.text(lx + 20, ly + 19.4, f"{math_it('D')}{sub('N')} = 0.15", size=6.6)
    cb.draw_box_and_ticks(
        xticks=list(range(5)),
        xticklabels=[f"10{sup('−5')}", f"10{sup('−4')}", f"10{sup('−3')}", f"10{sup('−2')}", f"10{sup('−1')}"],
        yticks=[0, 2, 4, 6, 8, 10],
        xlabel=f"Perturbation bound {math_it('ε')}",
        ylabel="Patch A (33) selections",
        title="Selection across perturbation amplitudes",
        xlabel_pad=19, ylabel_pad=24,
    )

    # Panels c & d: Competitor removal dose-response on Routes A & B
    cd_specs = [
        ("c", col_x[0], row_y[1], plan["routes"][0], summary["routes"][0],
         "Route A: baseline terminates at B (5)", "Remove 24 (top comp.)", "Remove 26 (control)"),
        ("d", col_x[1], row_y[1], plan["routes"][1], summary["routes"][1],
         "Route B: baseline terminates at 3", "Remove 3 (top comp.)", "Remove 17 (control)"),
    ]
    c_panels = []
    for ltr, px, py, r_plan, r_sum, ttl, lbl_top, lbl_ctrl in cd_specs:
        ax = PanelCanvas(px, py, aw, ah, (-0.08, 2.38), (1.642, 1.696))
        lo_f, hi_f = r_sum["tested_dose_threshold_bracket_fraction"]
        ax.vspan(lo_f * r_plan["dose_scale"], hi_f * r_plan["dose_scale"], fill=PALE_PURPLE, alpha=0.65)
        sel = [q for q in outcomes if q["route"] == r_plan["id"]]
        base = next(q for q in sel if q["arm"] == "none")
        y0 = float(base["last_living_theta"])
        e0 = float(base["extinct_theta"])
        for arm, col, mk, lbl in [("rank1", PURPLE, "o", lbl_top), ("lowrank", TEAL, "s", lbl_ctrl)]:
            qs = sorted([q for q in sel if q["arm"] == arm], key=lambda q: float(q["dose"]))
            ds = [0.0] + [float(q["dose"]) for q in qs]
            ys = [y0] + [float(q["last_living_theta"]) for q in qs]
            es = [e0] + [float(q["extinct_theta"]) for q in qs]
            ax.polyline(ds, ys, color=col, sw=0.75, dash="1.2,2.2")
            for dx, yv, ev in zip(ds, ys, es):
                ax.errorbar_up(dx, yv, ev, color=col, sw=0.7, cap=1.7)
                ax.marker(dx, yv, shape=mk, r=2.3, fill="white", stroke=col, sw=0.95)
        # legend cleanly placed in open whitespace (middle-right for c, lower-right for d)
        lx = px + aw - 92
        ly = (py + 46) if ltr == "c" else (py + 78)
        ax.rect(lx, ly, 88, 25, fill="white", fill_opacity=0.92, stroke="none", layer="fg")
        ax.marker(lx + 7, ly + 7, shape="o", r=2.1, fill="white", stroke=PURPLE, sw=0.95, data_coords=False, layer="fg")
        ax.text(lx + 14, ly + 9.4, lbl_top, size=6.3)
        ax.marker(lx + 7, ly + 18, shape="s", r=2.1, fill="white", stroke=TEAL, sw=0.95, data_coords=False, layer="fg")
        ax.text(lx + 14, ly + 20.4, lbl_ctrl, size=6.3)
        ax.draw_box_and_ticks(
            xticks=[0.0, 0.5, 1.0, 1.5, 2.0], xticklabels=["0", "0.5", "1.0", "1.5", "2.0"],
            yticks=[1.65, 1.67, 1.69], yticklabels=["1.65", "1.67", "1.69"],
            xlabel=f"Removed population {math_it('ΔN')}",
            ylabel=f"Persistence limit {math_it('θ')}{sub('end')}",
            title=ttl, xlabel_pad=19, ylabel_pad=28,
        )
        c_panels.append((ltr, ax))

    panel_specs = [
        {"letter": "a", "canvas": ca, "letter_dx": 34, "crop_margins": (42, 8, 16, 26)},
        {"letter": "b", "canvas": cb, "letter_dx": 28, "crop_margins": (35, 8, 16, 26)},
        {"letter": "c", "canvas": c_panels[0][1], "letter_dx": 34, "crop_margins": (40, 8, 16, 26)},
        {"letter": "d", "canvas": c_panels[1][1], "letter_dx": 34, "crop_margins": (40, 8, 16, 26)},
    ]
    save_figure_bundle("Figure_S5", W, H, panel_specs)


# ==============================================================================
# FIGURE S5: Distinct onset vs persistence boundaries & universal survival ceiling
# ==============================================================================
def build_s5():
    W, H = 526.0, 326.0
    aw, ah = 190.0, 110.0
    col_x = [46.0, 304.0]
    row_y = [22.0, 178.0]

    # Panel a: Path10 DN=0.1 vs DN=0.4
    p10 = read_json("data/supplementary/persistence_regimes/path10_result.json")
    f10 = read_json("data/supplementary/persistence_regimes/path10_folds.json")[0]
    q10 = read_json("data/supplementary/persistence_regimes/path10_entry_result.json")

    ca = PanelCanvas(col_x[0], row_y[0], aw, ah, (0.875, 1.335), (-0.03, 1.85))
    th_uni = [0.875 + (0.999999 - 0.875) * k / 120 for k in range(121)]
    n_uni = [(1.0 + math.sqrt(max(0.0, 1.0 - th * th))) / th for th in th_uni]
    ca.polyline(th_uni, n_uni, color=LIGHT, sw=0.9)
    ca.text(ca.sx(0.883), ca.sy(1.70), "homogeneous", size=6.6, color=GRAY)
    ca.vline(1.0, color=GRAY, sw=0.7, dash="5,2,1,2")
    ca.text(ca.sx(1.007), ca.sy(1.70), f"{math_it('θ')}{sub('H')}", size=6.8, color=GRAY)

    good = [r for r in p10["path"] if r["status"] == "pattern"]
    ts = [float(r["theta"]) for r in good]
    sts = [r["state"] for r in good]
    ms = [sum(s[:10]) / 10.0 for s in sts]
    # Segment across spatial jumps
    jumps = [k + 1 for k in range(len(sts) - 1) if max(abs(a - b) for a, b in zip(sts[k + 1], sts[k])) > 0.18]
    bounds = [0] + jumps + [len(ts)]
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        ca.polyline(ts[b0:b1], ms[b0:b1], color=BLUE, sw=1.3)
    for j in jumps:
        ca.polyline([ts[j - 1], ts[j]], [ms[j - 1], ms[j]], color=BLUE, sw=0.7, dash="1.5,2.0")
    hom1 = sum(p10["homogeneous_state"][:10]) / 10.0
    ca.polyline([p10["theta_entry"], p10["theta_entry"]], [hom1, ms[0]], color=BLUE, sw=0.7, dash="1.5,2.0")
    ca.marker(p10["theta_onset"], hom1, shape="o", r=2.1, fill="white", stroke=BLUE, sw=0.9)
    xf, yf = float(f10["theta_fold"]), sum(f10["state"][:10]) / 10.0
    ca.polyline([ts[-1], xf], [ms[-1], yf], color=BLUE, sw=1.3)
    ca.polyline([xf, xf], [yf, 0.0], color=BLUE, sw=0.7, dash="1.5,2.0")
    ca.marker(xf, yf, shape="o", r=2.2, fill="white", stroke=BLUE, sw=0.95)

    # DN=0.4 failure
    tq, yq = float(q10["theta_entry"]), sum(q10["homogeneous_state"][:10]) / 10.0
    ca.polyline([tq, tq], [yq, 0.0], color=PURPLE, sw=1.05, dash="1.5,2.0")
    ca.marker(float(q10["theta_onset"]), yq, shape="D", r=2.2, fill="white", stroke=PURPLE, sw=0.85)
    ca.text(ca.sx(1.015), ca.sy(0.06), "collapse", size=6.6, color=PURPLE)

    lx, ly = col_x[0] + aw - 64, row_y[0] + 6
    ca.rect(lx, ly, 59, 23, fill="white", fill_opacity=0.9, stroke="none", layer="fg")
    ca.fg_elems.append(f'<line x1="{lx+4:.2f}" y1="{ly+7:.2f}" x2="{lx+16:.2f}" y2="{ly+7:.2f}" stroke="{BLUE}" stroke-width="1.3"/>')
    ca.text(lx + 19, ly + 9.4, f"{math_it('D')}{sub('N')} = 0.1", size=6.6)
    ca.fg_elems.append(f'<line x1="{lx+4:.2f}" y1="{ly+17:.2f}" x2="{lx+16:.2f}" y2="{ly+17:.2f}" stroke="{PURPLE}" stroke-width="1.05" stroke-dasharray="1.5,2.0"/>')
    ca.text(lx + 19, ly + 19.4, f"{math_it('D')}{sub('N')} = 0.4", size=6.6)
    ca.draw_box_and_ticks(
        xticks=[0.9, 1.0, 1.1, 1.2, 1.3], xticklabels=["0.9", "1.0", "1.1", "1.2", "1.3"],
        yticks=[0.0, 0.5, 1.0, 1.5], yticklabels=["0", "0.5", "1.0", "1.5"],
        xlabel=f"Mortality {math_it('θ')}", ylabel=None,
        title="10-patch path: evasion versus collapse", xlabel_pad=19, ylabel_pad=26,
    )
    # Vector angle brackets around italic N in rotated ylabel ("Mean population <N>")
    ycx, ycy = col_x[0] - 26.0, row_y[0] + ah / 2.0
    ca.fg_elems.append(
        f'<g transform="translate({ycx:.2f},{ycy:.2f}) rotate(-90)">'
        f'<text x="-8.5" y="2.8" font-family="Arial, Helvetica, sans-serif" font-size="8.5" fill="{INK}" text-anchor="middle">Mean population</text>'
        f'<path d="M 29.8,-3.7 L 27.3,-0.4 L 29.8,2.9" fill="none" stroke="{INK}" stroke-width="0.75" stroke-linecap="round" stroke-linejoin="round"/>'
        f'<text x="33.4" y="2.8" font-family="Arial, Helvetica, sans-serif" font-size="8.5" font-style="italic" fill="{INK}" text-anchor="middle">N</text>'
        f'<path d="M 37.2,-3.7 L 39.7,-0.4 L 37.2,2.9" fill="none" stroke="{INK}" stroke-width="0.75" stroke-linecap="round" stroke-linejoin="round"/>'
        f'</g>'
    )

    # Panel b: Grid (9) vs Star (9) matched spectral gap lambda_2 = 1
    thr_rows = [r for r in read_csv("data/supplementary/persistence_regimes/THRESHOLDS.csv") if r["id"] in ("grid9", "star9")]
    cb = PanelCanvas(col_x[1], row_y[0], aw, ah, (0.315, 0.405), (-0.55, 1.65))
    cb.vline(1.0 / 3.0, color=INK, sw=0.95, dash="1.5,2.0", layer="fg")
    for k, (r, lbl, col) in enumerate(zip(thr_rows, ["Open lattice (9)", "Star (9)"], [ORANGE, BLUE])):
        dt, dp = float(r["DT"]), float(r["DP_hat"])
        cb.polyline([dt, dp], [k, k], color=GRAY, sw=2.2)
        cb.marker(dp, k, shape="o", r=3.1, fill=col, stroke="white", sw=0.7)
        cb.text(cb.sx(dp), cb.sy(k) - 7, f"{dp:.3f}", size=6.5, color=col, anchor="middle")
    cb.text(cb.sx(1.0 / 3.0) + 4, row_y[0] + 15, f"{math_it('D')}{sub('T')} = 1/3", size=6.8, color=INK)
    cb.text(cb.sx(1.0 / 3.0) + 4, row_y[0] + 24, f"({math_it('λ')}{sub('2')} = 1)", size=6.6, color=GRAY)
    cb.draw_box_and_ticks(
        xticks=[0.32, 0.34, 0.36, 0.38, 0.40],
        yticks=[0, 1], yticklabels=["Open lattice (9)", "Star (9)"],
        xlabel=f"Population dispersal {math_it('D')}{sub('N')}",
        ylabel="", title="Matched spectral gap, opposite regimes",
        xlabel_pad=19, ylabel_pad=28,
    )

    # Panel c: Four-patch star full leaf-branch fold vs single-source estimate
    full_folds = [r for r in read_csv("data/supplementary/persistence_regimes/FULL_FOLDS.csv")
                  if r["core"] == "single_leaf" and r["stable_other_directions"] == "True"]
    pred_rows = read_csv("data/supplementary/persistence_regimes/ENTRY_CAPACITY.csv")
    wit_rows = read_json("data/supplementary/persistence_regimes/STABLE_WITNESSES.json")

    cc = PanelCanvas(col_x[0], row_y[1], aw, ah, (0.30, 0.382), (0.988, 1.044))
    cc.hline(1.0, color=GRAY, sw=0.7, dash="5,2,1,2")
    cc.vline(1.0 / 3.0, color=INK, sw=0.95, dash="1.5,2.0")
    cc.polyline([float(r["DN"]) for r in full_folds], [float(r["theta_fold"]) for r in full_folds], color=BLUE, sw=1.35)
    cc.polyline([float(r["DN"]) for r in pred_rows], [float(r["leaf_capacity"]) for r in pred_rows], color=ORANGE, sw=1.15, dash="3.5,2.0")
    for w in wit_rows:
        if 0.30 <= float(w["DN"]) <= 0.382:
            cc.marker(float(w["DN"]), float(w["theta"]), shape="o", r=2.0, fill="white", stroke=TEAL, sw=0.9)
    lx, ly = col_x[0] + aw - 92, row_y[1] + 6
    cc.rect(lx, ly, 88, 34, fill="white", fill_opacity=0.92, stroke="none", layer="fg")
    cc.fg_elems.append(f'<line x1="{lx+4:.2f}" y1="{ly+7:.2f}" x2="{lx+16:.2f}" y2="{ly+7:.2f}" stroke="{BLUE}" stroke-width="1.35"/>')
    cc.text(lx + 19, ly + 9.3, "Full leaf-branch fold", size=6.2)
    cc.fg_elems.append(f'<line x1="{lx+4:.2f}" y1="{ly+17:.2f}" x2="{lx+16:.2f}" y2="{ly+17:.2f}" stroke="{ORANGE}" stroke-width="1.15" stroke-dasharray="3.5,2.0"/>')
    cc.text(lx + 19, ly + 19.3, f"Survival capacity {math_it('\u03ba\u0302')}", size=6.2)
    cc.marker(lx + 10, ly + 27, shape="o", r=1.8, fill="white", stroke=TEAL, sw=0.9, data_coords=False, layer="fg")
    cc.text(lx + 19, ly + 29.3, "Verified stable state", size=6.2)
    cc.draw_box_and_ticks(
        xticks=[0.30, 0.32, 0.34, 0.36, 0.38],
        yticks=[0.99, 1.00, 1.01, 1.02, 1.03, 1.04], yticklabels=["0.99", "1.00", "1.01", "1.02", "1.03", "1.04"],
        xlabel=f"Population dispersal {math_it('D')}{sub('N')}",
        ylabel=f"Persistence limit {math_it('θ')}",
        title="Four-patch star: stable postfold cutoff",
        xlabel_pad=19, ylabel_pad=28,
    )

    # Panel d: Exact universal ceiling (1 - 2DN)^2 / (4DN) + observed ensemble maxima & witnesses
    f2_rows = [r for r in read_json("data/derived/Figure_2_family_summary.json")["rows"] if r["panel"] == "end"]
    by_dn = {}
    for r in f2_rows:
        dn = float(r["DN"])
        by_dn[dn] = max(by_dn.get(dn, 0.0), float(r["maximum"]))

    cd = PanelCanvas(col_x[1], row_y[1], aw, ah, (0.04, 0.50), (3e-4, 7.0), ylog=True)
    ds_grid = [0.04 + (0.494 - 0.04) * k / 220 for k in range(221)]
    ceil_y = [((1.0 - 2.0 * d) ** 2) / (4.0 * d) for d in ds_grid]
    cd.polyline(ds_grid, ceil_y, color=BLUE, sw=1.5)
    # Observed 97-network ensemble max excess
    obs_pts = [(dn, mx - 1.0) for dn, mx in sorted(by_dn.items()) if 0.04 <= dn < 0.5 and mx > 1.0003]
    for dn, exc in obs_pts:
        cd.marker(dn, exc, shape="o", r=1.8, fill="white", stroke=PURPLE, sw=0.85)
    # Verified postfold states above DT: complete16, star9, star5, star4
    star_witnesses = [
        (0.100974, 1.099319 - 1.0),
        (0.34, 1.001 - 1.0),
        (0.36, 1.002342 - 1.0),
        (0.363926, 1.004998 - 1.0),
    ]
    for dx, exc in star_witnesses:
        cd.marker(dx, exc, shape="*", r=2.6, fill=CRIMSON, stroke=INK, sw=0.45)

    lx, ly = col_x[1] + 6, row_y[1] + ah - 39
    cd.rect(lx, ly, 107, 34, fill="white", fill_opacity=0.92, stroke="none", layer="fg")
    cd.fg_elems.append(f'<line x1="{lx+4:.2f}" y1="{ly+7:.2f}" x2="{lx+16:.2f}" y2="{ly+7:.2f}" stroke="{BLUE}" stroke-width="1.5"/>')
    cd.text(lx + 19, ly + 9.3, f"Ceiling (1−2{math_it('D')}{sub('N')}){sup('2')}/(4{math_it('D')}{sub('N')})", size=6.1)
    cd.marker(lx + 10, ly + 17, shape="o", r=1.8, fill="white", stroke=PURPLE, sw=0.9, data_coords=False, layer="fg")
    cd.text(lx + 19, ly + 19.3, "97-network ensemble max", size=6.1)
    cd.marker(lx + 10, ly + 27, shape="*", r=2.4, fill=CRIMSON, stroke=INK, sw=0.4, data_coords=False, layer="fg")
    cd.text(lx + 19, ly + 29.3, f"Stable states ({math_it('D')}{sub('N')} > {math_it('D')}{sub('T')})", size=6.1)

    cd.draw_box_and_ticks(
        xticks=[0.1, 0.2, 0.3, 0.4, 0.5],
        yticks=[1e-3, 1e-2, 1e-1, 1.0], yticklabels=[f"10{sup('−3')}", f"10{sup('−2')}", f"10{sup('−1')}", f"10{sup('0')}"],
        yminor=[2e-3, 4e-3, 6e-3, 8e-3, 2e-2, 4e-2, 6e-2, 8e-2, 2e-1, 4e-1, 6e-1, 8e-1, 2.0, 4.0, 6.0],
        xlabel=f"Population dispersal {math_it('D')}{sub('N')}",
        ylabel=f"Survival excess {math_it('θ')} − 1",
        title="Size-independent postfold ceiling",
        xlabel_pad=19, ylabel_pad=28,
    )

    panel_specs = [
        {"letter": "a", "canvas": ca, "letter_dx": 32, "crop_margins": (38, 8, 16, 26)},
        {"letter": "b", "canvas": cb, "letter_dx": 42, "crop_margins": (56, 8, 16, 26)},
        {"letter": "c", "canvas": cc, "letter_dx": 34, "crop_margins": (40, 8, 16, 26)},
        {"letter": "d", "canvas": cd, "letter_dx": 34, "crop_margins": (40, 8, 16, 26)},
    ]
    save_figure_bundle("Figure_S6", W, H, panel_specs)


def main():
    global OUT
    p = argparse.ArgumentParser(description="Render Supplementary Figures S1-S5 SVGs.")
    p.add_argument("--output", type=Path, default=ROOT / "output/supplementary")
    args = p.parse_args()
    OUT = str(args.output.resolve())
    os.makedirs(OUT, exist_ok=True)
    build_s1()
    build_s2()
    build_s3()
    build_s4()
    build_s5()
    print("Generated 5 supplementary figures in:", OUT)


if __name__ == "__main__":
    main()
