"""Compose Figure 2 from its square panels (vector PDFs) into one page (user layout, 2026-10-29).
Left tinted box 'Examples': a over b, with the line/marker style legend at the bottom.
Right tinted box 'All networks': c, d / e, f, with the family colour legend above panels e and f.
Writes figures/Figure_2/Figure_2.{pdf,png,svg}."""
from package_paths import WORK, FIGURE_WORK
import os, warnings
warnings.filterwarnings('ignore')
import pymupdf as fitz

HERE = str(FIGURE_WORK); P = os.path.join(HERE, 'Figure_2', 'square_panels'); OUT = os.path.join(HERE, 'Figure_2')
def rgb(h): return tuple(int(h[i:i + 2], 16)/255 for i in (1, 3, 5))
INK = rgb('#252B30'); LEFT_FILL, RIGHT_FILL = rgb('#EDF3F8'), rgb('#F5F2EC')
src = {k: fitz.open(os.path.join(P, f'Figure_2_{k}.pdf')) for k in 'abcdef'}
legS = fitz.open(os.path.join(P, 'Figure_2_legend_styles.pdf')); legF = fitz.open(os.path.join(P, 'Figure_2_legend_families.pdf'))
pw, ph = src['a'][0].rect.width, src['a'][0].rect.height
sw, sh = legS[0].rect.width, legS[0].rect.height; fw, fh = legF[0].rect.width, legF[0].rect.height
m, pad, gap, G, title = 6, 6, 2, 8, 9           # margins, inner padding, panel gap, box gap, title band (pt)
legH = max(sh, fh)
middle_gap = fh + 8
Lw, Rw = pw + 2*pad, 2*pw + gap + 2*pad
H = title + 2*ph + max(gap + 1 + sh, middle_gap) + 2*pad
W = m + Lw + G + Rw + m; Ht = m + H + m
doc = fitz.open(); page = doc.new_page(width=W, height=Ht)
xL, xR, y0 = m, m + Lw + G, m
for x, w, col in [(xL, Lw, LEFT_FILL), (xR, Rw, RIGHT_FILL)]:
    page.draw_rect(fitz.Rect(x, y0, x + w, y0 + H), color=None, fill=col, radius=0.03, overlay=False)
page.insert_text((xL + pad + 2, y0 + pad + 5), 'Examples', fontname='hebo', fontsize=7.5, color=INK)
page.insert_text((xR + pad + 2, y0 + pad + 5), 'All networks', fontname='hebo', fontsize=7.5, color=INK)
yt = y0 + pad + title
slots = {'a': (xL + pad, yt), 'b': (xL + pad, yt + ph + gap),
         'c': (xR + pad, yt), 'd': (xR + pad + pw + gap, yt),
         'e': (xR + pad, yt + ph + middle_gap), 'f': (xR + pad + pw + gap, yt + ph + middle_gap)}
for k, (x, y) in slots.items():
    page.show_pdf_page(fitz.Rect(x, y, x + pw, y + ph), src[k], 0)
    page.insert_text((x + 2, y + 10), k, fontname='hebo', fontsize=10.5, color=INK)
yl = yt + 2*ph + gap + 1
sx = xL + (Lw - sw)/2; page.show_pdf_page(fitz.Rect(sx, yl, sx + sw, yl + sh), legS, 0)
fx = xR + (Rw - fw)/2; yf = yt + ph + 4
page.show_pdf_page(fitz.Rect(fx, yf, fx + fw, yf + fh), legF, 0)
doc.save(os.path.join(OUT, 'Figure_2.pdf'))
page.get_pixmap(dpi=300).save(os.path.join(OUT, 'Figure_2.png'))
open(os.path.join(OUT, 'Figure_2.svg'), 'w').write(page.get_svg_image(text_as_path=False))
print('page %.1f x %.1f mm' % (W/72*25.4, Ht/72*25.4))
