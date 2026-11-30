"""Compose compact Figure 4 and the ring/star comparison in Supplementary Figure S4.
Retain the original route and threshold panels at their original physical size.
Source panel identities a..f are stable; main-text lettering is now a..d.
"""
from package_paths import WORK, FIGURE_WORK
import os, warnings
warnings.filterwarnings('ignore')
import pymupdf as fitz

HERE = str(FIGURE_WORK); P = os.path.join(HERE, 'Figure_4', 'square_panels'); OUT = os.path.join(HERE, 'Figure_4')
def rgb(h): return tuple(int(h[i:i + 2], 16)/255 for i in (1, 3, 5))
INK = rgb('#252B30'); FILLS = [rgb('#F3F4F2'), rgb('#EDF3F8'), rgb('#F5F2EC')]
src = {k: fitz.open(os.path.join(P, f'Figure_4_{k}.pdf')) for k in 'abcdef'}
src['degree'] = fitz.open(os.path.join(P, 'Figure_4_degree.pdf'))
src['probability'] = fitz.open(os.path.join(P, 'Figure_4_probability.pdf'))
# Pair each schematic with its corresponding stable-pattern atlas.
for original, side, label in [('b',0,'a'),('c',1,'b')]:
    atlas=src[original][0]; scheme=src['a'][0]
    clip=fitz.Rect(side*scheme.rect.width/2,0,(side+1)*scheme.rect.width/2,scheme.rect.height)
    width=atlas.rect.width; head=width*clip.height/clip.width
    combined=fitz.open(); cp=combined.new_page(width=width,height=head+atlas.rect.height+4)
    cp.show_pdf_page(fitz.Rect(0,0,width,head),src['a'],0,clip=clip)
    cp.show_pdf_page(fitz.Rect(0,head+4,width,cp.rect.height),src[original],0)
    stem=os.path.join(P,f'Figure_4_main_{label}')
    combined.save(stem+'.pdf');cp.get_pixmap(dpi=300).save(stem+'.png')
    open(stem+'.svg','w').write(cp.get_svg_image(text_as_path=False))
    src['main_'+label]=combined
size = {k: (src[k][0].rect.width, src[k][0].rect.height) for k in src}
m, pad, gap, G, title = 6, 6, 4, 8, 9
inner = size['b'][0]*2 + gap
Bw = inner + 2*pad; W = m + Bw + m
rows = [('Network symmetry and pattern persistence', ['main_a', 'main_b']),
        ('Branch reconnection redirects the route to survival', ['d', 'e'])]
letters = {'main_a': 'a', 'main_b': 'b', 'd': 'c', 'e': 'd'}
heights = [title + max(size[k][1] for k in ks) + 2*pad for _, ks in rows]
degree_scale=1.35*72/size['degree'][0]
side_width=size['probability'][0]
route_scale=(inner-side_width-2*gap)/(size['d'][0]+size['e'][0])
heights[1]=title+max(size['d'][1]*route_scale,size['probability'][1]+gap+size['degree'][1]*degree_scale)+2*pad
Ht = m + sum(heights) + G*(len(rows) - 1) + m
doc = fitz.open(); page = doc.new_page(width=W, height=Ht); y = m
for (name, ks), h, fill in zip(rows, heights, [FILLS[1], FILLS[2]]):
    page.draw_rect(fitz.Rect(m, y, m + Bw, y + h), color=None, fill=fill, radius=.03, overlay=False)
    page.insert_text((m + pad + 2, y + pad + 5), name, fontname='Helvetica-Bold', fontsize=7.5, color=INK)
    x=m+pad; yb=y+pad+title
    if ks == ['d','e']:
        for k in ks:
            w,hh=size[k];w*=route_scale;hh*=route_scale
            page.show_pdf_page(fitz.Rect(x,yb,x+w,yb+hh),src[k],0)
            page.insert_text((x+2,yb+10),letters[k],fontname='Helvetica-Bold',fontsize=10.5,color=INK)
            x+=w+gap
        ew,eh=size['probability']
        page.show_pdf_page(fitz.Rect(x,yb,x+ew,yb+eh),src['probability'],0)
        page.insert_text((x+2,yb+10),'e',fontname='Helvetica-Bold',fontsize=10.5,color=INK)
        ey=yb+eh+gap;ew,eh=size['degree'];ew*=degree_scale;eh*=degree_scale
        ex=x+(side_width-ew)/2
        page.show_pdf_page(fitz.Rect(ex,ey,ex+ew,ey+eh),src['degree'],0)
        page.insert_text((x+2,ey+10),'f',fontname='Helvetica-Bold',fontsize=10.5,color=INK)
    else:
        for k in ks:
            w,hh=size[k]
            page.show_pdf_page(fitz.Rect(x,yb,x+w,yb+hh),src[k],0)
            page.insert_text((x+2,yb+10),letters[k],fontname='Helvetica-Bold',fontsize=10.5,color=INK)
            x+=w+gap
    y+=h+G
os.makedirs(OUT,exist_ok=True)
doc.save(os.path.join(OUT,'Figure_4.pdf'))
page.get_pixmap(dpi=300).save(os.path.join(OUT,'Figure_4.png'))
open(os.path.join(OUT,'Figure_4.svg'),'w').write(page.get_svg_image(text_as_path=False))
print('page %.1f x %.1f mm' % (W/72*25.4,Ht/72*25.4))

# The numerical ring and star panels appear intact in Supplementary Figure S4.
supp = fitz.open()
sh = 2*m + title + max(size[k][1] for k in 'bc') + 2*pad
spage = supp.new_page(width=W, height=sh)
spage.draw_rect(fitz.Rect(m, m, W-m, sh-m), color=None, fill=FILLS[1], radius=.03, overlay=False)
spage.insert_text((m+pad+2, m+pad+5), 'Pattern sequences on a ring and a star', fontname='Helvetica-Bold', fontsize=7.5, color=INK)
x = m+pad
for original, label in [('b', 'a'), ('c', 'b')]:
    w, hh = size[original]
    spage.show_pdf_page(fitz.Rect(x, m+pad+title, x+w, m+pad+title+hh), src[original], 0)
    spage.insert_text((x+2, m+pad+title+10), label, fontname='Helvetica-Bold', fontsize=10.5, color=INK)
    x += w+gap
supp.save(os.path.join(OUT, 'Figure_S5.pdf'))
spage.get_pixmap(dpi=300).save(os.path.join(OUT, 'Figure_S5.png'))
open(os.path.join(OUT, 'Figure_S5.svg'), 'w').write(spage.get_svg_image(text_as_path=False))
