"""Figure 1 style: the shared final-size style of the 2026-10-28 manuscript figures (figures/five_figure_style.py).

No narrative titles inside plots. Letters, axes, parameter labels and identities
remain. All figures are authored at their final Word width, never shrunk.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text

WIDTH_MM=183.0
# Restore the established manuscript palette (before the unadopted gray restyle).
# Gray is reserved for references and background curves; data retain clear hues.
BLUE='#2166AC'; TEAL='#168C88'; ORANGE='#D78A2E'; PURPLE='#7356A2'
RED='#C24E65'; GRAY='#7B858B'; LIGHT='#C7CED0'; INK='#252B30'
FAMILY={'BA':'#2166AC','WS':'#D78A2E','ER':'#168C88','RR':'#5B74A8','Lattice':'#6E9C55','Empirical':'#41A5BE','Open grid':'#996B4A','RGG':'#168C88','Path':'#5B74A8','Cycle':'#6E9C55','Star':'#996B4A'}
# Role colours never identify a network family. Population dispersal uses a
# separate ordered scale, shared between all panels that encode D_N by colour.
HUB='#6C3483';LEAF='#BF4054'
CORE_COLORS=['#6C3483','#BF4054','#9A7300','#624D3D']
DN_COLORS={.01:'#79A7C8',.1:'#3F7BA6',.3:'#174E78'}
UNSTABLE=(0,(3,2));PREDICTED=(0,(1,2));REFERENCE=(0,(5,2,1,2))
def apply_figure_style(*, frame="open", font=None, sizes=(8, 7, 6), grid=False):
    """Copy of apply_figure_style from the figure-style kernel used when Figure 1 was drawn
    (~/.codex/skills/figure-style/kernel.py, 2026-10), so the package no longer depends on it."""
    if frame not in ("open", "boxed", "none"):
        raise ValueError(f"frame must be 'open'|'boxed'|'none', got {frame!r}")
    base, secondary, tick = sizes
    boxed = (frame == "boxed")
    rc = {"font.family": "sans-serif", "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
          "legend.fontsize": secondary, "xtick.labelsize": tick, "ytick.labelsize": tick, "axes.linewidth": 0.6,
          "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3, "ytick.major.size": 3,
          "xtick.major.width": 0.6, "ytick.major.width": 0.6,
          "axes.spines.top": boxed, "axes.spines.right": boxed,
          "axes.spines.left": frame != "none", "axes.spines.bottom": frame != "none",
          "axes.grid": bool(grid), "legend.frameon": False, "figure.dpi": 200, "savefig.dpi": 300,
          "savefig.bbox": "tight", "axes.titleweight": "normal", "axes.titlelocation": "left",
          "axes.labelweight": "normal", "lines.linewidth": 1.2, "patch.linewidth": 0.6,
          "pdf.fonttype": 42, "ps.fonttype": 42}
    if font:
        rc["font.sans-serif"] = [font, "DejaVu Sans"]
    mpl.rcParams.update(rc)

def apply():
    apply_figure_style(frame='boxed',sizes=(8.5,7.5,7.0))
    mpl.rcParams.update({'font.family':'Arial','mathtext.fontset':'stix','font.size':8.5,
      'axes.labelsize':8.5,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7.5,
      'axes.linewidth':0.65,'xtick.major.width':0.65,'ytick.major.width':0.65,
      'xtick.major.size':2.7,'ytick.major.size':2.7,'xtick.direction':'in','ytick.direction':'in',
      'xtick.top':True,'ytick.right':True,
      'axes.labelpad':3,'xtick.major.pad':2,'ytick.major.pad':2,
      'axes.spines.top':True,'axes.spines.right':True,'savefig.bbox':None,
      'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','figure.dpi':160,'savefig.dpi':300,
      'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'legend.frameon':False})

def figure(height_mm):
    apply();return plt.figure(figsize=(WIDTH_MM/25.4,height_mm/25.4))

def letter(fig,s,x,y):
    return fig.text(x,y,s,weight='bold',size=10.5,ha='left',va='top',color=INK)

def jump_path(ax,t,y,color=BLUE,lw=1.3,threshold=0.075,**kwargs):
    t=np.asarray(t);y=np.asarray(y);jump=np.flatnonzero(abs(np.diff(y))>threshold)
    cuts=np.r_[-1,jump,len(t)-1]
    for a,b in zip(cuts[:-1],cuts[1:]):ax.plot(t[a+1:b+1],y[a+1:b+1],color=color,lw=lw,**kwargs)
    for j in jump:
        ax.annotate('',xy=(t[j+1],y[j+1]),xytext=(t[j],y[j]),arrowprops={'arrowstyle':'->','lw':0.65,'color':color,'mutation_scale':5,'shrinkA':0,'shrinkB':0})

def save(fig,directory,stem,extra=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    fig.canvas.draw();r=fig.canvas.get_renderer();bb=fig.bbox
    ts=[(t,t.get_window_extent(r)) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    overlap=[]
    for i,(t,b) in enumerate(ts):
        for u,c in ts[i+1:]:
            if b.overlaps(c):overlap.append([t.get_text(),u.get_text()])
    outside=[t.get_text() for t,b in ts if b.x0<-.5 or b.y0<-.5 or b.x1>bb.x1+.5 or b.y1>bb.y1+.5]
    for ext in ['png','pdf','svg']:fig.savefig(directory/f'{stem}.{ext}',dpi=300,facecolor='white')
    info={'width_mm':WIDTH_MM,'height_mm':fig.get_figheight()*25.4,'text_overlap_candidates':overlap,'outside_text':outside,'narrative_panel_titles':False,'extra':extra or {}}
    (directory/f'{stem}_QA.json').write_text(json.dumps(info,indent=2));return info
