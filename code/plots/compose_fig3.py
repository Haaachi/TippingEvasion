"""Compose Figure 3 from its panels (vector PDFs), in the layout of Figure 2.
Top tinted box 'Focal patch': the wide schematic a. Bottom tinted box 'Patches and networks': b, c, d. No family
legend: d uses the family colours of Figure 2 (stated in the caption). Writes figures/Figure_3/Figure_3.{pdf,png,svg}."""
from package_paths import WORK, FIGURE_WORK
import os, warnings
warnings.filterwarnings('ignore')
import pymupdf as fitz

HERE = str(FIGURE_WORK); P = os.path.join(HERE, 'Figure_3', 'square_panels'); OUT = os.path.join(HERE, 'Figure_3')
def rgb(h): return tuple(int(h[i:i + 2], 16)/255 for i in (1, 3, 5))
INK = rgb('#252B30'); TOP_FILL, BOT_FILL = rgb('#EDF3F8'), rgb('#F5F2EC')
src = {k: fitz.open(os.path.join(P, f'Figure_3_{k}.pdf')) for k in 'abcd'}
aw, ah = src['a'][0].rect.width, src['a'][0].rect.height; pw, ph = src['b'][0].rect.width, src['b'][0].rect.height
m, pad, gap, G, title = 6, 6, 2, 8, 9
Bw = 3*pw + 2*gap + 2*pad; Th = title + ah + 2*pad; Bh = title + ph + 2*pad
W = m + Bw + m; Ht = m + Th + G + Bh + m
doc = fitz.open(); page = doc.new_page(width=W, height=Ht)
x0, yT, yB = m, m, m + Th + G
for y, h, col in [(yT, Th, TOP_FILL), (yB, Bh, BOT_FILL)]:
    page.draw_rect(fitz.Rect(x0, y, x0 + Bw, y + h), color=None, fill=col, radius=0.03, overlay=False)
page.insert_text((x0 + pad + 2, yT + pad + 5), 'Focal patch', fontname='hebo', fontsize=7.5, color=INK)
page.insert_text((x0 + pad + 2, yB + pad + 5), 'Patches and networks', fontname='hebo', fontsize=7.5, color=INK)
ax_ = x0 + (Bw - aw)/2; ay = yT + pad + title
page.show_pdf_page(fitz.Rect(ax_, ay, ax_ + aw, ay + ah), src['a'], 0); page.insert_text((x0 + pad + 2, ay + 10), 'a', fontname='hebo', fontsize=10.5, color=INK)
yb = yB + pad + title
for i, k in enumerate('bcd'):
    x = x0 + pad + i*(pw + gap)
    page.show_pdf_page(fitz.Rect(x, yb, x + pw, yb + ph), src[k], 0)
    page.insert_text((x + 2, yb + 10), k, fontname='hebo', fontsize=10.5, color=INK)
doc.save(os.path.join(OUT, 'Figure_3.pdf'))
page.get_pixmap(dpi=300).save(os.path.join(OUT, 'Figure_3.png'))
open(os.path.join(OUT, 'Figure_3.svg'), 'w').write(page.get_svg_image(text_as_path=False))
print('page %.1f x %.1f mm' % (W/72*25.4, Ht/72*25.4))
