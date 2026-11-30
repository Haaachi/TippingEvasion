"""Render formal letter-free Panel d and Panel e SVGs (Option 1 stacked twin panels)
into paper/figures/Figure_5/panels/Figure_5_d.svg and Figure_5_e.svg.

Minimalist in-panel text: removes redundant 'Stable', 'Saddle', and 'suppressed'
in-plot labels; relies on the shared legend in Figure_5.ai's card header.
"""

import argparse
import json
import math
import os
import xml.sax.saxutils as sax
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = os.path.join(str(ROOT), "data/derived/rgg_morse")

INK = "#252B30"
GRAY = "#7B858B"
FAINT = "#E6EAEB"
HUB = "#6C3483"    # Patch A (purple)
LEAF = "#BF4054"   # Patch B (crimson)

# Exact geometry matching Figure_5.ai white plot box width (194.616 pt)
SVG_W = 248.0
SVG_H = 202.0
AX_X = 44.392
AX_W = 194.616
AX_H = 80.0
GAP_Y = 6.0
TOP_Y = 4.256
BOT_Y = TOP_Y + AX_H + GAP_Y  # 90.256 -> bottom at 170.256


def esc(s):
    return sax.escape(str(s))


def math_it(txt):
    return f'<tspan font-style="italic">{esc(txt)}</tspan>'


def sub(txt):
    return f'<tspan dy="1.8" font-size="68%">{esc(txt)}</tspan><tspan dy="-1.8">&#x200B;</tspan>'


def sup(txt):
    return f'<tspan dy="-2.3" font-size="68%">{esc(txt)}</tspan><tspan dy="2.3">&#x200B;</tspan>'


class Canvas:
    def __init__(self, ax_x, ax_y, ax_w, ax_h, xlim, ylim):
        self.ax_x = ax_x
        self.ax_y = ax_y
        self.ax_w = ax_w
        self.ax_h = ax_h
        self.xlim = xlim
        self.ylim = ylim
        self.bg_elems = []
        self.data_elems = []
        self.fg_elems = []

    def sx(self, x):
        x0, x1 = self.xlim
        return self.ax_x + (x - x0) / (x1 - x0) * self.ax_w

    def sy(self, y):
        y0, y1 = self.ylim
        return self.ax_y + (1.0 - (y - y0) / (y1 - y0)) * self.ax_h

    def clip_segment(self, x0, y0, x1, y1):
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
                    if t > t1:
                        return None
                    if t > t0:
                        t0 = t
                else:
                    if t < t0:
                        return None
                    if t < t1:
                        t1 = t
        return (x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy)

    def polyline(self, xs, ys, color=INK, sw=1.45, dash=None, layer="data"):
        if len(xs) < 2:
            return
        pts = [(self.sx(x), self.sy(y)) for x, y in zip(xs, ys)]
        segs = []
        cur = []
        for i in range(len(pts) - 1):
            cl = self.clip_segment(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
            if cl is None:
                if cur:
                    segs.append(cur)
                    cur = []
            else:
                ax, ay, bx, by = cl
                if not cur:
                    cur = [(ax, ay), (bx, by)]
                elif abs(cur[-1][0] - ax) < 0.05 and abs(cur[-1][1] - ay) < 0.05:
                    cur.append((bx, by))
                else:
                    segs.append(cur)
                    cur = [(ax, ay), (bx, by)]
        if cur:
            segs.append(cur)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        for seg in segs:
            d = "M " + " L ".join(f"{px:.2f},{py:.2f}" for px, py in seg)
            getattr(self, f"{layer}_elems").append(
                f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw:.2f}" '
                f'stroke-linecap="round" stroke-linejoin="round"{da}/>'
            )

    def hline(self, y, color=FAINT, sw=0.65):
        py = self.sy(y)
        if self.ax_y <= py <= self.ax_y + self.ax_h:
            self.bg_elems.append(
                f'<line x1="{self.ax_x:.2f}" y1="{py:.2f}" x2="{self.ax_x + self.ax_w:.2f}" y2="{py:.2f}" '
                f'stroke="{color}" stroke-width="{sw:.2f}"/>'
            )

    def vline(self, x, color=FAINT, sw=0.65):
        px = self.sx(x)
        if self.ax_x <= px <= self.ax_x + self.ax_w:
            self.bg_elems.append(
                f'<line x1="{px:.2f}" y1="{self.ax_y:.2f}" x2="{px:.2f}" y2="{self.ax_y + self.ax_h:.2f}" '
                f'stroke="{color}" stroke-width="{sw:.2f}"/>'
            )

    def line(self, x0, y0, x1, y1, color=GRAY, sw=0.5, dash=None, data_coords=True, layer="bg"):
        if data_coords:
            x0, y0 = self.sx(x0), self.sy(y0)
            x1, y1 = self.sx(x1), self.sy(y1)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        getattr(self, f"{layer}_elems").append(
            f'<line x1="{x0:.2f}" y1="{y0:.2f}" x2="{x1:.2f}" y2="{y1:.2f}" '
            f'stroke="{color}" stroke-width="{sw:.2f}" stroke-linecap="round"{da}/>'
        )

    def arrow(self, x0, y0, x1, y1, color=INK, sw=0.85, dash=None, head_len=3.8, head_w=1.9,
              double=False, data_coords=True, layer="fg"):
        if data_coords:
            px0, py0 = self.sx(x0), self.sy(y0)
            px1, py1 = self.sx(x1), self.sy(y1)
        else:
            px0, py0, px1, py1 = x0, y0, x1, y1
        dx, dy = px1 - px0, py1 - py0
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return
        ux, uy = dx / dist, dy / dist
        nx, ny = -uy, ux
        sx0 = px0 + (head_len * 0.72 * ux if double else 0.0)
        sy0 = py0 + (head_len * 0.72 * uy if double else 0.0)
        sx1 = px1 - head_len * 0.72 * ux
        sy1 = py1 - head_len * 0.72 * uy
        da = f' stroke-dasharray="{dash}"' if dash else ""
        getattr(self, f"{layer}_elems").append(
            f'<line x1="{sx0:.2f}" y1="{sy0:.2f}" x2="{sx1:.2f}" y2="{sy1:.2f}" '
            f'stroke="{color}" stroke-width="{sw:.2f}" stroke-linecap="round"{da}/>'
        )
        p1 = (px1, py1)
        p2 = (px1 - head_len * ux + head_w * nx, py1 - head_len * uy + head_w * ny)
        p3 = (px1 - head_len * ux - head_w * nx, py1 - head_len * uy - head_w * ny)
        pts_str = f"{p1[0]:.2f},{p1[1]:.2f} {p2[0]:.2f},{p2[1]:.2f} {p3[0]:.2f},{p3[1]:.2f}"
        getattr(self, f"{layer}_elems").append(f'<polygon points="{pts_str}" fill="{color}"/>')
        if double:
            q1 = (px0, py0)
            q2 = (px0 + head_len * ux + head_w * nx, py0 + head_len * uy + head_w * ny)
            q3 = (px0 + head_len * ux - head_w * nx, py0 + head_len * uy - head_w * ny)
            qpts = f"{q1[0]:.2f},{q1[1]:.2f} {q2[0]:.2f},{q2[1]:.2f} {q3[0]:.2f},{q3[1]:.2f}"
            getattr(self, f"{layer}_elems").append(f'<polygon points="{qpts}" fill="{color}"/>')

    def marker(self, x, y, shape="o", r=2.1, fill="white", stroke=INK, sw=0.85, layer="fg"):
        px, py = self.sx(x), self.sy(y)
        if not (self.ax_x - 0.5 <= px <= self.ax_x + self.ax_w + 0.5 and self.ax_y - 0.5 <= py <= self.ax_y + self.ax_h + 0.5):
            return
        if shape == "o":
            s = f'<circle cx="{px:.2f}" cy="{py:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        else:
            d = r * 1.75
            s = f'<rect x="{px - d/2:.2f}" y="{py - d/2:.2f}" width="{d:.2f}" height="{d:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}"/>'
        getattr(self, f"{layer}_elems").append(s)

    def text(self, x, y, body_xml, size=6.0, color=INK, anchor="start", weight="normal", rotate=None, data_coords=False, layer="fg"):
        px, py = (self.sx(x), self.sy(y)) if data_coords else (x, y)
        rot = f' transform="rotate({rotate},{px:.2f},{py:.2f})"' if rotate is not None else ""
        wt = f' font-weight="{weight}"' if weight != "normal" else ""
        getattr(self, f"{layer}_elems").append(
            f'<text x="{px:.2f}" y="{py:.2f}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{size}" fill="{color}" text-anchor="{anchor}"{wt}{rot}>{body_xml}</text>'
        )

    def multiline_text(self, x, y, lines, line_h=6.9, size=6.0, color=INK, anchor="start", weight="normal", layer="fg"):
        for i, line in enumerate(lines):
            self.text(x, y + i * line_h, line, size=size, color=color, anchor=anchor, weight=weight, data_coords=False, layer=layer)

    def draw_gap_label(self, cx_data, y_base_px):
        px = self.sx(cx_data)
        rad_x = px - 1.0
        rad_d = (
            f"M {rad_x - 3.2:.2f},{y_base_px - 2.0:.2f} "
            f"L {rad_x - 2.3:.2f},{y_base_px - 2.0:.2f} "
            f"L {rad_x - 1.1:.2f},{y_base_px + 0.5:.2f} "
            f"L {rad_x + 0.5:.2f},{y_base_px - 5.5:.2f} "
            f"L {rad_x + 24.5:.2f},{y_base_px - 5.5:.2f}"
        )
        self.text(rad_x - 5.6, y_base_px, "Gap \u221d", size=5.6, color=INK, anchor="end")
        self.fg_elems.append(
            f'<path d="{rad_d}" fill="none" stroke="{INK}" stroke-width="0.55" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        inside = f"{math_it('D')}{sub('N')} &#x2212; {math_it('D')}{sub('*')}"
        self.text(rad_x + 1.5, y_base_px, inside, size=5.6, color=INK, anchor="start")

    def draw_frame(self, xticks, yticks, xticklabels=None, yticklabels=None,
                   xlabel=None, ylabel=None, left_color=INK, xlabel_pad=16.5, ylabel_pad=26.5):
        self.bg_elems.insert(0, f'<rect x="{self.ax_x:.2f}" y="{self.ax_y:.2f}" width="{self.ax_w:.2f}" height="{self.ax_h:.2f}" fill="white"/>')
        self.fg_elems.append(f'<rect x="{self.ax_x:.2f}" y="{self.ax_y:.2f}" width="{self.ax_w:.2f}" height="{self.ax_h:.2f}" fill="none" stroke="{INK}" stroke-width="0.65"/>')
        t_maj = 2.3
        for i, v in enumerate(xticks):
            px = self.sx(v)
            self.fg_elems.append(f'<line x1="{px:.2f}" y1="{self.ax_y + self.ax_h:.2f}" x2="{px:.2f}" y2="{self.ax_y + self.ax_h - t_maj:.2f}" stroke="{INK}" stroke-width="0.65"/>')
            self.fg_elems.append(f'<line x1="{px:.2f}" y1="{self.ax_y:.2f}" x2="{px:.2f}" y2="{self.ax_y + t_maj:.2f}" stroke="{INK}" stroke-width="0.65"/>')
            lbl = xticklabels[i] if xticklabels is not None else f"{v:g}"
            if lbl != "":
                self.text(px, self.ax_y + self.ax_h + 7.6, lbl, size=6.0, color=INK, anchor="middle")
        for i, v in enumerate(yticks):
            py = self.sy(v)
            self.fg_elems.append(f'<line x1="{self.ax_x:.2f}" y1="{py:.2f}" x2="{self.ax_x + t_maj:.2f}" y2="{py:.2f}" stroke="{left_color}" stroke-width="0.65"/>')
            self.fg_elems.append(f'<line x1="{self.ax_x + self.ax_w:.2f}" y1="{py:.2f}" x2="{self.ax_x + self.ax_w - t_maj:.2f}" y2="{py:.2f}" stroke="{INK}" stroke-width="0.65"/>')
            lbl = yticklabels[i] if yticklabels is not None else f"{v:g}"
            if lbl != "":
                self.text(self.ax_x - 3.0, py + 2.0, lbl, size=6.0, color=left_color, anchor="end")
        if xlabel:
            self.text(self.ax_x + self.ax_w / 2, self.ax_y + self.ax_h + xlabel_pad, xlabel, size=6.9, color=INK, anchor="middle")
        if ylabel:
            self.text(self.ax_x - ylabel_pad, self.ax_y + self.ax_h / 2, ylabel, size=6.8, color=left_color, anchor="middle", rotate=-90)

    def render(self):
        return "\n".join(self.bg_elems + self.data_elems + self.fg_elems)


def load_data():
    with open(os.path.join(DATA_DIR, "organizer_morse.json"), "r", encoding="utf-8") as f:
        org = json.load(f)
    with open(os.path.join(DATA_DIR, "local_morse_slices.json"), "r", encoding="utf-8") as f:
        sl = json.load(f)
    return org, sl


def extract_runs(sl, org, side, val_fn):
    theta_star = org["theta"]
    out = []
    for branch in (0, 1):
        rows = sorted([r for r in sl["rows"] if r["side"] == side and r["chart_branch"] == branch], key=lambda r: r["u"])
        if not rows:
            continue
        cur_u = rows[0]["unstable"]
        xs = [(rows[0]["theta"] - theta_star) * 1e5]
        ys = [val_fn(rows[0])]
        for prev, curr in zip(rows[:-1], rows[1:]):
            dx_p = (prev["theta"] - theta_star) * 1e5
            dx_c = (curr["theta"] - theta_star) * 1e5
            if curr["unstable"] != cur_u or abs(curr["u"] - prev["u"]) > 2.1e-5 or abs(dx_c - dx_p) > 6.5:
                if len(xs) >= 2:
                    out.append((cur_u, xs, ys))
                cur_u = curr["unstable"]
                xs = [dx_c]
                ys = [val_fn(curr)]
            else:
                xs.append(dx_c)
                ys.append(val_fn(curr))
        if len(xs) >= 2:
            out.append((cur_u, xs, ys))
    return out


def find_states(sl, org, side):
    theta_star = org["theta"]
    cands = [r for r in sl["rows"] if r["side"] == side and abs((r["theta"] - theta_star) * 1e5) < 4.0]
    return {num: min(cands, key=lambda r, u_t=u_target: abs(r["u"] - u_t)) for num, u_target in [(1, 0.001), (2, -0.001)]}


def render_panel(org, sl, side, out_svg_path):
    theta_star = org["theta"]
    na_star = org["state"][32]
    nb_star = org["state"][4]
    xlim = (-4.0, 4.0)
    ylim_a = (2.1153, 2.1247)
    ylim_b = (2.3995, 2.4089)

    ca = Canvas(AX_X, TOP_Y, AX_W, AX_H, xlim, ylim_a)
    cb = Canvas(AX_X, BOT_Y, AX_W, AX_H, xlim, ylim_b)

    ca.hline(na_star, color=FAINT, sw=0.65)
    ca.vline(0.0, color=FAINT, sw=0.65)
    cb.hline(nb_star, color=FAINT, sw=0.65)
    cb.vline(0.0, color=FAINT, sw=0.65)

    for unst, xs, ys in extract_runs(sl, org, side, lambda r: r["state"][32]):
        if unst == 0:
            ca.polyline(xs, ys, color=HUB, sw=1.45)
        elif unst == 1:
            ca.polyline(xs, ys, color=GRAY, sw=0.95, dash="3.0,2.0")

    for unst, xs, ys in extract_runs(sl, org, side, lambda r: r["state"][4]):
        if unst == 0:
            cb.polyline(xs, ys, color=LEAF, sw=1.45)
        elif unst == 1:
            cb.polyline(xs, ys, color=GRAY, sw=0.95, dash="3.0,2.0")

    states = find_states(sl, org, side)
    for num in (1, 2):
        q = states[num]
        qx = (q["theta"] - theta_star) * 1e5
        qya, qyb = q["state"][32], q["state"][4]
        ca.marker(qx, qya, shape="s", r=2.0, fill="white", stroke=INK, sw=0.8)
        cb.marker(qx, qyb, shape="s", r=2.0, fill="white", stroke=INK, sw=0.8)
        dy_a = 9.0 if num == 1 else -5.5
        dy_b = -5.5 if num == 1 else 9.0
        ca.text(ca.sx(qx), ca.sy(qya) + dy_a, str(num), size=6.0, weight="bold", anchor="middle")
        cb.text(cb.sx(qx), cb.sy(qyb) + dy_b, str(num), size=6.0, weight="bold", anchor="middle")

    if side < 0:
        ca.text(ca.sx(3.75), TOP_Y + 9.5, f"{math_it('D')}{sub('N')} &lt; {math_it('D')}{sub('*')}", size=5.8, anchor="end")
        ca.text(ca.sx(3.75), TOP_Y + 17.5, "Before reconnection", size=5.7, anchor="end")

        rows_s = [r for r in sl["rows"] if r["side"] == -1 and r["unstable"] == 0]
        tail = min(rows_s, key=lambda r: abs(r["state"][32] - 2.1170))
        tip = min(rows_s, key=lambda r: abs(r["state"][32] - 2.1157))
        ca.arrow((tail["theta"] - theta_star) * 1e5, tail["state"][32],
                 (tip["theta"] - theta_star) * 1e5, tip["state"][32], color=INK, sw=0.9)
        cb.arrow((tail["theta"] - theta_star) * 1e5, tail["state"][4],
                 (tip["theta"] - theta_star) * 1e5, tip["state"][4], color=INK, sw=0.9)
        cb.multiline_text(cb.sx(1.25), cb.sy(2.4066), ["Patch B peak", "survives"],
                          line_h=6.8, size=6.0, color=LEAF, weight="bold", anchor="start")
    else:
        ca.text(ca.sx(3.75), TOP_Y + 9.5, f"{math_it('D')}{sub('N')} &gt; {math_it('D')}{sub('*')}", size=5.8, anchor="end")
        ca.text(ca.sx(3.75), TOP_Y + 17.5, "After reconnection", size=5.7, anchor="end")

        folds = sorted(sl["folds"], key=lambda r: r["theta"])
        xL = (folds[0]["theta"] - theta_star) * 1e5
        xR = (folds[1]["theta"] - theta_star) * 1e5
        for xf, ua, ub in [(xL, folds[0]["state"][32], folds[0]["state"][4]),
                           (xR, folds[1]["state"][32], folds[1]["state"][4])]:
            pxf = ca.sx(xf)
            # Continuous dotted fold guide spanning from upper fold into lower box
            ca.line(pxf, ca.sy(ua), pxf, BOT_Y + AX_H, color=GRAY, sw=0.5, dash="1.2,1.6", data_coords=False, layer="bg")
            ca.marker(xf, ua, shape="o", r=2.1, fill="white", stroke=HUB, sw=0.95)
            cb.marker(xf, ub, shape="o", r=2.1, fill="white", stroke=LEAF, sw=0.95)

        ca.arrow(xL, na_star, xR, na_star, color=INK, sw=0.6, head_len=3.0, head_w=1.5, double=True)
        ca.draw_gap_label(0.5 * (xL + xR), ca.sy(na_star) - 3.6)

        ca.arrow(xL, folds[0]["state"][32] + 0.00025, xL, 2.1244, color=INK, sw=0.85, dash="2.2,2.0")
        ca.multiline_text(ca.sx(xL) + 4.5, ca.sy(2.1237), ["Patch A peak", "survives"],
                          line_h=6.8, size=6.0, color=HUB, weight="bold", anchor="start")
        cb.arrow(xL, folds[0]["state"][4] - 0.00025, xL, 2.3999, color=INK, sw=0.85, dash="2.2,2.0")

    ca.draw_frame(
        xticks=[-3, 0, 3], xticklabels=["", "", ""],
        yticks=[2.116, 2.120, 2.124], yticklabels=["2.116", "2.120", "2.124"],
        ylabel=f"Population density {math_it('N')}{sub('A')}", left_color=HUB, ylabel_pad=26.5
    )
    cb.draw_frame(
        xticks=[-3, 0, 3], xticklabels=["\u22123", "0", "3"],
        yticks=[2.400, 2.404, 2.408], yticklabels=["2.400", "2.404", "2.408"],
        xlabel=f"Mortality offset ({math_it('θ')} &#x2212; {math_it('θ')}{sub('*')}) × 10{sup('5')}",
        ylabel=f"Population density {math_it('N')}{sub('B')}", left_color=LEAF,
        xlabel_pad=16.5, ylabel_pad=26.5
    )

    svg = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SVG_W:.2f}pt" height="{SVG_H:.2f}pt" viewBox="0 0 {SVG_W:.2f} {SVG_H:.2f}">\n'
        f'{ca.render()}\n{cb.render()}\n</svg>\n'
    )
    with open(out_svg_path, "w", encoding="utf-8") as f:
        f.write(svg)
    print("Wrote", out_svg_path)


def main():
    p = argparse.ArgumentParser(description="Render Figure 5d,e local Morse section SVGs.")
    p.add_argument("--output", type=Path, default=ROOT / "output/Figure_5/panels")
    args = p.parse_args()
    out_dir = args.output.resolve()
    os.makedirs(out_dir, exist_ok=True)
    org, sl = load_data()
    render_panel(org, sl, -1, str(out_dir / "Figure_5_d.svg"))
    render_panel(org, sl, +1, str(out_dir / "Figure_5_e.svg"))


if __name__ == "__main__":
    main()
