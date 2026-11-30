"""Replace only Figure 1b's plot interior, preserving the accepted author artwork.

Input: data/derived/figure1_layout/author_figure1.png (fixed author baseline).
The original a/c artwork remains raster; the new b interior is vector in PDF/SVG.
Run: env/py code/plots/update_fig1_panel_b.py
"""
from pathlib import Path
import argparse,hashlib,json,tempfile
import numpy as np
from PIL import Image
import pymupdf as fitz
import fig1_bifurcation as b
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'data/derived/figure1_layout/author_figure1.png'
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'paper/figures/Figure_1');args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
 base=Image.open(SOURCE).convert('RGB');W,H=base.size
 assert (W,H)==(1937,1406)
 panel=out/'source_b';panel.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(prefix='fig1-b-') as t:
  b.OUT=Path(t);b.st.apply();b.main()
  new=Image.open(Path(t)/'b.png').convert('RGB');sw,sh=new.size
  # Map the schematic frame onto the existing author frame; keep the frame itself.
  sf=(.143*sw,(1-(1-60/72+.595))*sh,(.143+.805*1.04)*sw,(60/72)*sh)
  tf=(134.5,776.5,925.5,1242.0);box=(137,779,924,1240)
  sx=(sf[2]-sf[0])/(tf[2]-tf[0]);sy=(sf[3]-sf[1])/(tf[3]-tf[1])
  clip=(sf[0]+(box[0]-tf[0])*sx,sf[1]+(box[1]-tf[1])*sy,sf[0]+(box[2]-tf[0])*sx,sf[1]+(box[3]-tf[1])*sy)
  patch=new.transform((box[2]-box[0],box[3]-box[1]),Image.Transform.EXTENT,clip,Image.Resampling.BICUBIC)
  final=base.copy();final.paste(patch,box[:2])
  # The author baseline contains a raster label; replace only its white margin.
  label_box=(42,625,90,1280)
  lw,lh=label_box[2]-label_box[0],label_box[3]-label_box[1]
  label_fig=plt.figure(figsize=(lw/300,lh/300),dpi=300,facecolor='white')
  label_fig.text(.5,.42,r'Maximum population density, $N_{\max}$',
                 rotation=90,ha='center',va='center',fontsize=7.6,color=b.INK)
  for ext in ('png','pdf'):
   label_fig.savefig(Path(t)/f'axis_label.{ext}',dpi=300,facecolor='white',bbox_inches=None)
  plt.close(label_fig)
  final.paste(Image.open(Path(t)/'axis_label.png').convert('RGB').resize((lw,lh)),label_box[:2])
  final.save(out/'Figure_1.png')
  # Preserve all author pixels outside this small edit exactly.
  changed=np.any(np.asarray(final)!=np.asarray(base),axis=2)
  for region in (box,label_box):changed[region[1]:region[3],region[0]:region[2]]=False
  assert not changed.any()
  for ext in ('png','pdf','svg'):(panel/f'Figure_1_b.{ext}').write_bytes((Path(t)/f'b.{ext}').read_bytes())
  qa=json.loads((Path(t)/'b_layout.json').read_text());assert qa['patterned_family_connected']
  pagew=183/25.4*72;scale=pagew/W;doc=fitz.open();page=doc.new_page(width=pagew,height=H*scale)
  page.insert_image(page.rect,filename=str(SOURCE))
  src=fitz.open(Path(t)/'b.pdf');pw,ph=src[0].rect.width,src[0].rect.height
  page.show_pdf_page(fitz.Rect(*(v*scale for v in box)),src,0,clip=fitz.Rect(clip[0]*pw/sw,clip[1]*ph/sh,clip[2]*pw/sw,clip[3]*ph/sh),keep_proportion=False)
  label_rect=fitz.Rect(*(v*scale for v in label_box))
  page.draw_rect(label_rect,color=None,fill=(1,1,1))
  label_pdf=fitz.open(Path(t)/'axis_label.pdf')
  page.show_pdf_page(label_rect,label_pdf,0)
  doc.save(out/'Figure_1.pdf');(out/'Figure_1.svg').write_text(page.get_svg_image(text_as_path=False));doc.close();src.close()
  qa.update(author_source=str(SOURCE.relative_to(ROOT)),author_source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),edited_pixel_rectangles=[box,label_box],outside_rectangles_pixel_identical=True,composite_vector_scope='panel b plot interior and updated vertical label; retained author artwork is raster')
  (out/'Figure_1_QA.json').write_text(json.dumps(qa,indent=2))
 print('Updated Figure 1b; all pixels outside plot interior preserved.')
if __name__=='__main__':main()
