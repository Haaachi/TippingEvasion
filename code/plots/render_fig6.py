"""Unified Figure 6 renderer matching the exact visual style, markers, palette, and PyMuPDF composition of Figures 2–5.

Two conceptual orderings followed by four calculated network examples.
Reads exact onset and single-patch capacity curves from figure6_theory data;
exports a composite and six letter-free panels to the requested output directory.
"""
from pathlib import Path
import argparse, json, types
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[2]
S = types.ModuleType('style')
sp = ROOT / 'code/plots/clean_style.py'
exec(compile(sp.read_text().replace('from package_paths import WORK, FIGURE_WORK\n', ''), str(sp), 'exec'), S.__dict__)


def setup_style():
    S.apply()
    mpl.rcParams.update({
        'font.size': 7,
        'axes.labelsize': 7,
        'xtick.labelsize': 6.5,
        'ytick.labelsize': 6.5,
        'legend.fontsize': 6,
        'axes.labelpad': 2.5,
        'xtick.major.size': 2.3,
        'ytick.major.size': 2.3,
        'axes.linewidth': 0.65,
        'xtick.major.width': 0.65,
        'ytick.major.width': 0.65,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
    })


def save_panel(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.patch.set_alpha(0.0)
    for ax in fig.axes:
        ax.set_facecolor('white')
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(out_dir / f'{stem}.{ext}', dpi=300)
    plt.close(fig)


# Harmonized palette derived from Figures 1–4 (clean_style.py, Fig 1b, Fig 3a/b, Fig 4f)
PALETTE = dict(
    hom_fill='#EBF1F6',
    hom_text='#344E64',
    inst_fill='#E6DFEE',
    inst_text=S.HUB,          # '#6C3483'
    evas_fill='#D6ECE6',
    evas_text='#0B4F49',
    finite_fill='#F5E5C6',
    finite_text='#7A4512',
    none_fill='#F2F2F2',
    none_text='#596168',
)

CASES = [
    dict(
        name='ONSET_WITHOUT_EVASION',
        letter='a',
        box_title='Turing onset without tipping evasion',
        DT=0.86,
        DP=0.54,
        order=r'$D_P < D_T$',
    ),
    dict(
        name='PERSISTENCE_BEYOND_ONSET',
        letter='b',
        box_title='Tipping evasion without Turing onset',
        DT=0.54,
        DP=0.87,
        order=r'$D_T < D_P$',
    ),
]

PW, PH = 3.30, 2.20
AX_RECT = [0.165, 0.145, 0.795, 0.795]


def onset_curve(x, dt):
    return 1.0 - 0.54 * np.maximum(1.0 - np.asarray(x) / dt, 0.0) ** 2


def upper_curve(x, dp):
    t = np.asarray(x) / dp
    return 1.0 + 0.80 * np.maximum(1.0 - t, 0.0) / (1.0 + 1.2*t)


def render_regime_panel(out_dir: Path, case: dict):
    setup_style()
    dt, dp = case['DT'], case['DP']
    letter = case['letter']

    fig = plt.figure(figsize=(PW, PH))
    ax = fig.add_axes(AX_RECT)

    x = np.linspace(0, 1, 1200)
    xp = np.linspace(0, dp, 800)
    xt = np.linspace(0, dt, 800)

    # Region fills
    ax.fill_between(x, 0.35, 1.0, color=PALETTE['hom_fill'], lw=0, zorder=0)
    ax.fill_between(xt, onset_curve(xt, dt), 1.0, color=PALETTE['inst_fill'], lw=0, zorder=1)
    ax.fill_between(x, 1.0, 1.90, color=PALETTE['none_fill'], lw=0, zorder=0)
    ax.fill_between(xp, 1.0, upper_curve(xp, dp), color=PALETTE['evas_fill'], lw=0, zorder=2)

    if dp < dt:
        xi = np.linspace(dp, dt, 500)
        ax.fill_between(xi, onset_curve(xi, dt), 1.0,
                        color=PALETTE['inst_fill'], lw=0, zorder=3)
    if dt < dp:
        xi = np.linspace(dt, dp, 500)
        ax.fill_between(xi, 1.0, upper_curve(xi, dp), color=PALETTE['finite_fill'], lw=0, zorder=3)
        ax.plot([dt, dt], [1.0, float(upper_curve(dt, dp))],
                color=PALETTE['evas_text'], lw=1.0, ls=S.UNSTABLE, zorder=5)

    # Boundary curves: solid INK for postfold persistence boundary, dashed HUB for Turing onset
    ax.plot(xp, upper_curve(xp, dp), color=S.INK, lw=1.35, zorder=5)
    ax.plot(xt, onset_curve(xt, dt), color=S.HUB, lw=1.2, ls=S.UNSTABLE, zorder=5)
    ax.axhline(1.0, color=S.GRAY, lw=0.75, ls=S.REFERENCE, zorder=6)

    # Threshold markers matching Figures 2–5: open diamond at D_T (onset), open circle at D_P (fold/persistence cutoff)
    ax.scatter([dp], [1.0], s=22, marker='o', facecolor='white', edgecolor=S.INK, lw=0.95, zorder=8)
    ax.scatter([dt], [1.0], s=20, marker='D', facecolor='white', edgecolor=S.HUB, lw=0.95, zorder=8)

    # Direct region labels in Figure 2–4 typography
    ax.text(0.65, 0.56, 'Homogeneous\npersistence',
            color=PALETTE['hom_text'], fontsize=6.4, weight='bold',
            ha='center', va='center', linespacing=1.12, zorder=8)
    ax.text(0.18 if letter == 'a' else 0.15, 0.90 if letter == 'a' else 0.925, 'Pattern-forming\ninstability',
            color=PALETTE['inst_text'], fontsize=6.2, weight='bold',
            ha='center', va='center', linespacing=1.12, zorder=8)
    ax.text(0.12 if letter == 'a' else 0.18, 1.24 if letter == 'a' else 1.28, 'Tipping\nevasion',
            color=PALETTE['evas_text'], fontsize=6.6, weight='bold',
            ha='center', va='center', linespacing=1.12, zorder=8)
    ax.text(0.67, 1.60, 'No stable\npattern',
            color=PALETTE['none_text'], fontsize=6.4, weight='bold',
            ha='center', va='center', linespacing=1.12, zorder=8)

    # Curve annotations
    ax.text(0.965, 0.945, case['order'], transform=ax.transAxes,
            fontsize=6.8, weight='bold', color=S.INK, ha='right', va='top', zorder=9)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.35, 1.90)
    ax.set_xlabel(r'Population dispersal $D_N$')
    ax.set_ylabel(r'Mortality $\theta$')

    ticks = sorted([(dt, r'$D_T$'), (dp, r'$D_P$')])
    S.ticks(ax, 'x', [p[0] for p in ticks], [p[1] for p in ticks])
    S.ticks(ax, 'y', [1.0], [r'$\theta_H=1$'])

    save_panel(fig, out_dir, f'panel_{letter}')


EXAMPLES = [('c','path16'),('d','cycle16'),('e','star9'),('f','complete16')]
EW, EH = (PW-4/72)/2, 1.65
DATA = ROOT/'data/derived/figure6_theory'


def render_example(out_dir, letter, row, data_dir):
    setup_style()
    fig=plt.figure(figsize=(EW,EH))
    ax=fig.add_axes([.24,.23,.71,.59])
    with np.load(data_dir/(row['id']+'.npz')) as z:
        d=z['DN'];cap=z['capacity_envelope'];onset=z['onset_envelope']
        allcap=z['capacity_by_patch'];allmodes=z['onset_by_mode']
    # Secondary curves expose the maximization/minimization, without extra labels.
    for curve in allcap.T:
        visible=np.where(curve>=1-1e-12,np.maximum(curve,1),np.nan)
        ax.plot(d,visible,color='#C4D6D1',lw=.35,alpha=.6,zorder=1)
    for curve in allmodes.T:ax.plot(d,curve,color='#D6CDDE',lw=.35,alpha=.45,zorder=1)
    # Shade the physical interval between the fold and the relevant curve,
    # not an entire vertical strip that would include other regimes.
    dp,dt=row['DP_hat'],row['DT'];lo,hi=sorted([dp,dt])
    inside=(d>=lo-1e-12)&(d<=hi+1e-12)
    if row['side']=='left':
        ax.fill_between(d,onset,1,where=inside,color=PALETTE['inst_fill'],lw=0,zorder=0)
    else:
        ax.fill_between(d,1,cap,where=inside,color=PALETTE['finite_fill'],lw=0,zorder=0)
    # Mark the endpoint interval at its true horizontal scale, without a zoom.
    bracket_y=.76
    ax.plot([lo,lo,hi,hi],[.84,bracket_y,bracket_y,.84],
            color=S.HUB if row['side']=='left' else PALETTE['finite_text'],
            lw=.85,zorder=7)
    for x in (lo,hi):
        ax.plot([x,x],[.86,.98],color='#A0A8AD',lw=.45,ls=(0,(2,2)),zorder=3)
    ax.axhline(1,color=S.GRAY,lw=.65,ls=S.REFERENCE,zorder=2)
    ax.plot(d,np.where(cap>=1-1e-12,np.maximum(cap,1),np.nan),
            color=PALETTE['evas_text'],lw=1.2,zorder=4)
    ax.plot(d,onset,color=S.HUB,lw=1.05,ls=S.UNSTABLE,zorder=4)
    ax.scatter([dp],[1],marker='o',s=15,facecolor='white',edgecolor=PALETTE['evas_text'],lw=.8,zorder=8)
    ax.scatter([dt],[1],marker='D',s=15,facecolor='white',edgecolor=S.HUB,lw=.8,zorder=8)
    if 'stable_witness' in row:
        w=row['stable_witness'];ax.scatter([w['DN']],[w['theta']],marker='*',s=21,facecolor=S.LEAF,edgecolor='white',lw=.25,zorder=9)
    ax.set(xlim=(-.01,.53),ylim=(.35,3.02))
    S.ticks(ax,'x',[0,.25,.5],['0','0.25','0.5']);S.ticks(ax,'y',[.5,1,2,3],['0.5','1','2','3'])
    ax.tick_params(labelsize=6,length=2,pad=1.5)
    ax.set_xlabel(r'Population dispersal $D_N$',fontsize=6,labelpad=2)
    ax.set_ylabel(r'Mortality $\theta$',fontsize=6,labelpad=2)
    fig.text(.56,.975,row['title'],fontsize=7,ha='center',va='top',color=S.INK)
    # An inset identifies topology and all symmetry-tied optimal patches at the cutoff.
    graphax=fig.add_axes([.64,.55,.28,.24]);A=np.asarray(row['adjacency']);xy=np.asarray(row['coordinates'])
    xy=(xy-xy.mean(0))/max(np.ptp(xy,axis=0).max(),1e-12)
    edges=[xy[[i,j]] for i,j in zip(*np.where(np.triu(A)>0))]
    graphax.add_collection(LineCollection(edges,colors='#B3BEC3',linewidths=.25,alpha=.6))
    colors=['#CB693D' if i+1 in row['best_at_cutoff'] else '#8C9BA5' for i in range(len(A))]
    graphax.scatter(xy[:,0],xy[:,1],s=5,c=colors,edgecolors='white',linewidths=.2)
    graphax.set(xlim=(-.64,.64),ylim=(-.64,.64));graphax.set_aspect('equal');graphax.axis('off')
    save_panel(fig,out_dir,f'panel_{letter}')


def compose_figure6(out_dir: Path, results):
    def rgb(h):return tuple(int(h[i:i+2],16)/255 for i in (1,3,5))
    ink=rgb('#252B30');src={k:fitz.open(out_dir/f'panel_{k}.pdf') for k in 'abcdef'}
    pw,ph=src['a'][0].rect.width,src['a'][0].rect.height
    ew,eh=src['c'][0].rect.width,src['c'][0].rect.height
    m,pad,G,title,gap=6,6,8,0,4
    bw=pw+2*pad
    bh=title+ph+eh+2*pad+5
    W=2*m+2*bw+G;H=2*m+bh
    doc=fitz.open();page=doc.new_page(width=W,height=H)
    for x,fill,c in [(m,'#F6F7F8',CASES[0]),(m+bw+G,'#F6F7F8',CASES[1])]:
        page.draw_rect(fitz.Rect(x,m,x+bw,m+bh),color=None,fill=rgb(fill),radius=.03,overlay=False)
        y=m+pad+title;k=c['letter']
        page.show_pdf_page(fitz.Rect(x+pad,y,x+pad+pw,y+ph),src[k],0)
        page.insert_text((x+pad+2,y+10),k,fontname='Helvetica-Bold',fontsize=10.5,color=ink)
    y0=m+pad+title+ph+5
    placements={'c':(0,0,0),'d':(0,1,0),'e':(1,0,0),'f':(1,1,0)}
    for k,(group,col,row) in placements.items():
        x=m+group*(bw+G)+pad+col*(ew+gap);y=y0+row*(eh+gap)
        page.show_pdf_page(fitz.Rect(x,y,x+ew,y+eh),src[k],0)
    doc.save(out_dir/'Figure_6.pdf');page.get_pixmap(dpi=300).save(out_dir/'Figure_6.png')
    (out_dir/'Figure_6.svg').write_text(page.get_svg_image(text_as_path=False))
    doc.close()
    (out_dir/'Figure_6.json').write_text(json.dumps(dict(schematic_panels=['a','b'],
        calculated_panels=dict(EXAMPLES),data='data/derived/figure6_theory/RESULTS.json',
        scope=results['scope'],width_mm=W/72*25.4,height_mm=H/72*25.4),indent=2))
    print(f'Figure6: {W/72*25.4:.1f} x {H/72*25.4:.1f} mm, 2 illustrations + 4 computed examples.')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path,
                   required=True)
    p.add_argument('--data',type=Path,default=DATA)
    args = p.parse_args()
    out_dir = args.output.resolve()
    for c in CASES:
        render_regime_panel(out_dir, c)
    results=json.loads((args.data/'RESULTS.json').read_text());byid={r['id']:r for r in results['graphs']}
    for letter,ident in EXAMPLES:render_example(out_dir,letter,byid[ident],args.data)
    compose_figure6(out_dir,results)


if __name__ == '__main__':
    main()
