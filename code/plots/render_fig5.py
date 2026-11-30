"""Unified Figure 5 renderer matching the exact visual style and PyMuPDF composition of Figures 2, 3, and 4.

Reads rgg_morse, rgg_paths and verified local route results. Writes the accepted manuscript Figure 5.
"""
from pathlib import Path
import argparse, csv, json, types
import numpy as np
from scipy.optimize import brentq
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, ConnectionPatch
import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/derived/rgg_morse'
S = types.ModuleType('style')
sp = ROOT / 'code/plots/clean_style.py'
exec(compile(sp.read_text().replace('from package_paths import WORK, FIGURE_WORK\n', ''), str(sp), 'exec'), S.__dict__)


def setup_style():
    S.apply()
    mpl.rcParams.update({
        'savefig.bbox': None,
        'font.size': 7,
        'axes.labelsize': 7,
        'xtick.labelsize': 6,
        'ytick.labelsize': 6,
        'legend.fontsize': 6,
        'axes.labelpad': 2,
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


# Shared top-row geometry: panel_a and panel_b have identical height (2.42 in)
# and identical top/bottom axes alignment so their white boxes line up horizontally.
TOP_H = 2.45
PA_W = 1.25
PB_W = 2.55
PC_W = 2.95
TOP_Y1, TOP_H1 = 0.545, 0.390   # upper box vertical [y0, height] in figure fraction
TOP_Y2, TOP_H2 = 0.125, 0.375   # lower box vertical [y0, height] in figure fraction

# Shared bottom-row geometry: panel_c and panel_d have identical dimensions
BOT_W = 3.40
BOT_H = 2.05
BOT_AX = [0.165, 0.195, 0.795, 0.745]


def render_panel_a(out_dir: Path):
    setup_style()
    g=np.load(DATA/'network.npz');xy=g['coordinates'];A=g['adjacency'].astype(float)
    fig=plt.figure(figsize=(PA_W,TOP_H));ax=fig.add_axes([.09,.17,.88,.72])
    edges=np.array([xy[[i,j]] for i,j in zip(*np.where(np.triu(A,1)))])
    ax.add_collection(LineCollection(edges,colors='#B7C3CC',linewidths=.65,zorder=1))
    ax.scatter(*xy.T,s=22,facecolor='#89A5BC',edgecolor=S.INK,lw=.4,zorder=3)
    ax.set(xlim=(-.06,1.06),ylim=(-.06,1.06));ax.set_aspect('equal');ax.axis('off')
    fig.text(.53,.925,'RGG network',ha='center',fontsize=7)
    save_panel(fig,out_dir,'panel_a')


def render_local_context(out_dir: Path):
    setup_style()
    g=np.load(DATA/'network.npz');xy=g['coordinates'];A=g['adjacency'].astype(float)
    fig=plt.figure(figsize=(6.15,.60))
    edges=np.array([xy[[i,j]] for i,j in zip(*np.where(np.triu(A,1)))])
    for num,left in [(1,.10),(2,.57)]:
        ax=fig.add_axes([left,.05,.30,.90])
        ax.add_collection(LineCollection(edges,colors='#DFE2E4',linewidths=.55,zorder=0))
        other=np.array([i for i in range(36) if i not in [32,4]])
        ax.scatter(*xy[other].T,s=8,c='#D4DADF',edgecolors='none',zorder=1)
        ax.plot(xy[[32,4],0],xy[[32,4],1],color=S.INK,lw=1.15,zorder=3)
        for idx,col,label,off in [(32,S.HUB,'33',(-.035,-.055)),(4,S.LEAF,'5',(.035,-.055))]:
            ax.scatter(*xy[idx],s=75,c=col,edgecolors='white',lw=.9,zorder=4)
            ax.text(*(xy[idx]+off),label,fontsize=7,color=col,ha='center',weight='bold')
        # Arrows encode signed steady-state deviations, not time-directed migration.
        for idx,col,up in [(32,S.HUB,num==2),(4,S.LEAF,num==1)]:
            x=xy[idx,0];y=xy[idx,1]+.04
            ax.annotate('',xy=(x,y+.055 if up else y),xytext=(x,y if up else y+.055),arrowprops={'arrowstyle':'-|>','color':col,'lw':.9,'mutation_scale':7},zorder=5)
        ax.set(xlim=(.29,.69),ylim=(.22,.48));ax.set_aspect('equal');ax.axis('off')
        fig.text(left-.025,.78,str(num),fontsize=8,weight='bold',ha='center')

    fig.text(.5,.52,r'$\delta N_i=N_i-N_{i,*}$',ha='center',va='center',fontsize=7,color=S.INK)
    save_panel(fig,out_dir,'local_context')


def render_panel_b(out_dir: Path):
    setup_style()
    rows = list(csv.DictReader((DATA / 'MEAN_ABUNDANCE_ENSEMBLE.csv').open()))
    m = json.loads((DATA / 'organizer_morse.json').read_text())
    th_star = m['theta']

    fig = plt.figure(figsize=(PB_W, TOP_H))
    ax = fig.add_axes([0.185, TOP_Y1, 0.785, TOP_H1])
    bx = fig.add_axes([0.185, TOP_Y2, 0.785, TOP_H2], sharex=ax)

    # Homogeneous branches (matching Figure 2a,b style: solid stable, dashed unstable, open square fold at theta_H=1)
    th_hom = np.linspace(0.6, 1.0, 400)
    n_up = (1.0 + np.sqrt(np.clip(1.0 - th_hom**2, 0, None))) / th_hom
    n_lo = (1.0 - np.sqrt(np.clip(1.0 - th_hom**2, 0, None))) / th_hom
    graph = np.load(DATA / 'network.npz')['adjacency'].astype(float)
    eigenvalues = np.linalg.eigvalsh(np.diag(graph.sum(axis=1)) - graph)
    onset_candidates = []
    for lam in eigenvalues[1:]:
        if 0.05 < 1.0 / (2.0 + lam):
            n = brentq(lambda n: 2*n*(1+lam-n*n)/(lam*(1+n*n)*(1+n*n+lam))-0.05,
                       1.0, np.sqrt(1.0+lam))
            onset_candidates.append(2*n/(1+n*n))
    th_onset_005 = min(onset_candidates)
    ax.plot(th_hom[th_hom <= th_onset_005], n_up[th_hom <= th_onset_005], color=S.GRAY, lw=0.85, zorder=1)
    ax.plot(th_hom[th_hom >= th_onset_005], n_up[th_hom >= th_onset_005], color=S.GRAY, lw=0.75, ls=S.UNSTABLE, zorder=1)
    ax.plot(th_hom, n_lo, color=S.GRAY, lw=0.75, ls=S.UNSTABLE, zorder=1)
    ax.scatter([1.0], [1.0], s=11, marker='s', facecolor='white', edgecolor=S.GRAY, lw=0.7, zorder=5)

    cols = {
        0.05: '#79ACD1',
        0.1: S.DN_COLORS[0.1],
        0.2: S.DN_COLORS[0.2],
        0.3: S.DN_COLORS[0.3],
    }
    handles = []
    for d, col in cols.items():
        q = [r for r in rows if abs(float(r['DN']) - d) < 1e-10 and r['displayed'] == 'True']
        arr = np.array([[float(r[k]) for k in ('theta', 'mean_patch_mean_abundance', 'mean_pattern_amplitude')] for r in q])
        ax.plot(arr[:, 0], arr[:, 1], color=col, lw=0.45, alpha=0.55, zorder=2)
        bx.plot(arr[:, 0], arr[:, 2], color=col, lw=0.45, alpha=0.55, zorder=2)
        ax.scatter(arr[:, 0], arr[:, 1], s=10, c=col, marker='o', edgecolor='white', lw=0.22, zorder=3)
        bx.scatter(arr[:, 0], arr[:, 2], s=12, c=col, marker='^', edgecolor='white', lw=0.22, zorder=3)
        handles.append(Line2D([], [], ls='-', lw=0.6, marker='o', color=col, ms=3.2,
                              mec='white', mew=0.2, label=rf'$D_N={d:g}$'))

    for a in (ax, bx):
        a.axvline(1.0, color=S.GRAY, ls=S.REFERENCE, lw=0.6, zorder=0)

    ax.text(1.012, 2.95, r'$\theta_H$', va='top', ha='left', color=S.INK, fontsize=6.0)

    ax.set_xlim(0.6, 2.15)
    ax.set_ylim(-0.08, 3.15)
    bx.set_ylim(-0.05, 1.38)
    ax.set_ylabel('Mean population\ndensity $\\overline{N}$')
    bx.set_ylabel(r'Pattern amplitude $A$')
    bx.set_xlabel(r'Mortality $\theta$')

    S.ticks(bx, 'x', [0.6, 1.0, 1.5, 2.0], ['0.6', '1.0', '1.5', '2.0'])
    plt.setp(ax.get_xticklabels(), visible=False)
    S.ticks(ax, 'y', [0, 1, 2, 3])
    S.ticks(bx, 'y', [0, 0.5, 1.0], ['0', '0.5', '1.0'])

    ax.legend(handles=handles, ncol=2, loc='upper right', fontsize=5.5,
              handlelength=1.1, columnspacing=0.8, handletextpad=0.35)
    save_panel(fig, out_dir, 'panel_b')


def render_morse_panel(out_dir: Path, letter: str, side: int):
    setup_style()
    m = json.loads((DATA / 'organizer_morse.json').read_text())
    chart = json.loads((DATA / 'local_morse_slices.json').read_text())

    fig = plt.figure(figsize=(BOT_W, BOT_H))
    ax = fig.add_axes(BOT_AX)

    # Zero-coordinate crosshairs at the Morse organizer (theta_*, N_*)
    ax.axhline(m['state'][32], color=S.FAINT, lw=0.65, zorder=0)
    ax.axvline(0, color=S.FAINT, lw=0.65, zorder=0)

    # Plot stable segments (solid purple)
    for branch in (0, 1):
        rows = sorted([r for r in chart['rows'] if r['side'] == side and r['chart_branch'] == branch], key=lambda r: r['u'])
        for i in range(len(rows) - 1):
            a, b = rows[i], rows[i + 1]
            if a['unstable'] != 0 or b['unstable'] != 0:
                continue
            xx = (np.array([a['theta'], b['theta']]) - m['theta']) * 1e5
            yy = np.array([a['state'][32], b['state'][32]])
            if abs(b['u'] - a['u']) > 2.1e-5 or abs(xx[1] - xx[0]) > 6.5:
                continue
            ax.plot(xx, yy, color=S.HUB, ls='-', lw=1.45, solid_capstyle='round', zorder=4)

    # Plot 1D unstable saddle segments (connected dashed runs)
    for branch in (0, 1):
        rows = sorted([r for r in chart['rows'] if r['side'] == side and r['chart_branch'] == branch and r['unstable'] == 1],
                      key=lambda r: r['u'])
        if not rows:
            continue
        xx = np.array([(r['theta'] - m['theta']) * 1e5 for r in rows])
        yy = np.array([r['state'][32] for r in rows])
        uu = np.array([r['u'] for r in rows])
        splits = np.flatnonzero((abs(np.diff(xx)) > 6.5) | (abs(np.diff(uu)) > 2.1e-5)) + 1
        for q in np.split(np.arange(len(rows)), splits):
            if len(q) > 1:
                ax.plot(xx[q], yy[q], color=S.GRAY, ls=S.UNSTABLE, lw=1.0, zorder=3)

    if side < 0:
        # Direct curve labels in Figure 4d/e style, positioned cleanly away from the top-left header
        ax.text(.75, 2.1172, 'stable', fontsize=5.8, color=S.HUB, ha='left', va='center')
        ax.text(2.1, 2.1223, 'saddle', fontsize=5.8, color=S.INK, ha='center', va='top', rotation=13)
        ax.text(0.965, 0.94,
                '$D_N < D_*$\nbefore reconnection',
                transform=ax.transAxes, fontsize=5.7, color=S.INK, ha='right', va='top', linespacing=1.15)

    else:
        v = np.array(m['v_reduced'])
        n0 = np.array(m['state'][:36])
        fold_pts = []
        for fold in chart['folds']:
            u_f = float(fold['state'][32])
            x_f = float(fold['theta'] - m['theta']) * 1e5
            fold_pts.append((x_f, u_f))
            ax.scatter([x_f], [u_f], s=18, facecolor='white', edgecolor=S.HUB, lw=0.9, zorder=7)

        fold_pts.sort(key=lambda p: p[0])
        (xL, uL), (xR, uR) = fold_pts



        # Fold gap double-headed arrow matching Figure 4e inset
        y_gap = m['state'][32]
        ax.plot([xL, xL], [uL, y_gap], color=S.GRAY, lw=0.45, ls=(0, (1, 1.5)), zorder=2)
        ax.plot([xR, xR], [uR, y_gap], color=S.GRAY, lw=0.45, ls=(0, (1, 1.5)), zorder=2)
        ax.annotate('', (xR, y_gap), (xL, y_gap),
                    arrowprops=dict(arrowstyle='<->', lw=0.55, color=S.INK, shrinkA=0, shrinkB=0, mutation_scale=4.5),
                    zorder=6)
        ax.text(0.5 * (xL + xR), y_gap + 0.00022, r'gap $\propto\sqrt{D_N-D_*}$',
                fontsize=5.5, color=S.INK, ha='center', va='bottom')

        
        
        ax.text(0.965, 0.94,
                '$D_N > D_*$\nafter reconnection',
                transform=ax.transAxes, fontsize=5.7, color=S.INK, ha='right', va='top', linespacing=1.15)

    if side>0:
        release_path=DATA/'route_outcomes/release_results.json'
        outcomes=json.loads(release_path.read_text())
        landing=min(outcomes,key=lambda r:r['overshoot'])
        fold=min(chart['folds'],key=lambda r:r['theta'])
        xf=(fold['theta']-m['theta'])*1e5;nf=fold['state'][32]
        assert landing['N33']>2.1247 and landing['alpha']<0
        ax.annotate('',xy=(xf,2.12445),xytext=(xf,nf+.00020),
                    arrowprops=dict(arrowstyle='-|>',color=S.INK,lw=.85,linestyle=(0,(2,2)),mutation_scale=7),zorder=9)
        ax.text(xf+.27,2.12440,'Patch 33 peak\nsurvives',fontsize=6,color=S.HUB,ha='left',va='top',weight='bold',linespacing=1.1)
    else:
        outcomes=json.loads((DATA/'route_outcomes/left_route_results.json').read_text())
        assert all(r['N5']>r['N33'] and r['rows'][-1]['alpha']<0 for r in outcomes)
        # Follow the computed stable branch in the direction of increasing theta.
        stable=[r for r in chart['rows'] if r['side']==side and r['unstable']==0]
        tail=min(stable,key=lambda r:abs(r['state'][32]-2.1170))
        tip=min(stable,key=lambda r:abs(r['state'][32]-2.1158))
        xy=lambda r:((r['theta']-m['theta'])*1e5,r['state'][32])
        assert tip['theta']>tail['theta']
        ax.annotate('',xy=xy(tip),xytext=xy(tail),
                    arrowprops=dict(arrowstyle='-|>',color=S.INK,lw=1,mutation_scale=8),zorder=9)
        ax.text(1.10,2.11615,'Patch 5 peak\nsurvives',fontsize=6,color=S.LEAF,ha='left',va='center',weight='bold',linespacing=1.1)

    selected=[]
    base=np.array(m['state'][:36])
    for num,coord in [(1,.001),(2,-.001)]:
        candidates=[r for r in chart['rows'] if r['side']==side and abs((r['theta']-m['theta'])*1e5)<4]
        q=min(candidates,key=lambda r:abs(r['u']-coord))
        x=(q['theta']-m['theta'])*1e5;y=q['state'][32]
        ax.scatter(x,y,s=16,marker='s',facecolor='white',edgecolor=S.INK,lw=.7,zorder=8)
        off=(0,-13) if num==1 else (0,8)
        ax.annotate(str(num),(x,y),xytext=off,textcoords='offset points',ha='center',fontsize=6,weight='bold',zorder=9)
        selected.append(dict(number=num,DN=q['DN'],theta=q['theta'],unstable=q['unstable'],state=q['state'],delta_N=(np.array(q['state'][:36])-base).tolist()))
    (out_dir/f'branch_patterns_{"c" if side<0 else "d"}.json').write_text(json.dumps(selected,indent=2))
    ax.set_xlim(-4, 4)
    ax.set_ylim(2.1153, 2.1247)
    S.ticks(ax, 'x', [-3,0,3])
    S.ticks(ax, 'y', [2.116,2.120,2.124], ['2.116','2.120','2.124'])
    ax.set_xlabel(r'Mortality offset $(\theta-\theta_*)\times10^5$')
    ax.set_ylabel(r'Population density $N_{33}$')
    save_panel(fig, out_dir, f'panel_{letter}')


def render_terminal_panel(out_dir: Path):
    """Observed terminal-core selection, ordered by degree, with area = history fraction."""
    from collections import Counter
    setup_style()
    summary=json.loads((ROOT/'data/derived/rgg_paths/RGG_PATH_SUMMARY.json').read_text())
    deg=np.load(DATA/'network.npz')['adjacency'].sum(1).astype(int)
    order=['36','3','32','9','19','5','14','22','33','24','25','4','23','34','Multi']
    ym={c:len(order)-1-i for i,c in enumerate(order)}
    fig=plt.figure(figsize=(PC_W,TOP_H));ax=fig.add_axes([.275,.125,.695,.81])
    for c,col in [('33','#F0E9F5'),('5','#FBECEF')]:
        ax.axhspan(ym[c]-.43,ym[c]+.43,color=col,lw=0,zorder=0)
    rows=[]
    for g in summary['groups']:
        if g['epsilon'] is not None or g['DN']>.35:continue
        dn=float(g['DN']);counts=Counter()
        for core,n in g['terminal_sources'].items():counts['Multi' if ';' in core else core]+=n
        assert sum(counts.values())==g['n_histories']==50
        for core,n in counts.items():
            assert core in ym
            col=S.HUB if core=='33' else S.LEAF if core=='5' else '#5D7B94'
            marker='D' if core=='Multi' else 'o'
            ax.scatter(dn,ym[core],s=(100*n/g['n_histories'])*.475,marker=marker,c=col,edgecolor='white',lw=.3,zorder=4)
            rows.append(dict(DN=dn,core=core,degree=None if core=='Multi' else int(deg[int(core)-1]),count=n,total=50,percentage=100*n/g['n_histories']))
    ax.scatter(.1,ym['33'],marker='x',s=18,c=S.HUB,lw=.85,zorder=5)
    ax.annotate('Highest predicted\ncapacity; unreached (0%)', xy=(.1,ym['33']), xytext=(.19,8.0),
                fontsize=5.2,color=S.HUB,ha='left',va='center',weight='bold',linespacing=1.2,
                arrowprops=dict(arrowstyle='-',color=S.HUB,lw=.55,shrinkA=3,shrinkB=4))
    ax.text(.118,ym['5']+.05,'28%',color=S.LEAF,fontsize=5.5,ha='left',va='center')
    # Size key in unoccupied top-right space. Areas are proportional to percentages.
    ax.text(.275,14.05,'Selection frequency',ha='center',va='center',fontsize=5.5)
    for x,n in [(.23,20),(.32,100)]:
        ax.scatter(x,12.8,s=n*.475,c='#5D7B94',edgecolor='white',lw=.3)
        ax.text(x,11.95,f'{n}%',ha='center',va='center',fontsize=5.5)
    ax.set(xlim=(-.02,.38),ylim=(-.8,14.8))
    S.ticks(ax,'x',[0,.1,.2,.3],['0','0.1','0.2','0.3'])
    S.ticks(ax,'y',[ym[c] for c in order],[f'{c} ($k={deg[int(c)-1]}$)' if c!='Multi' else 'Multicore' for c in order])
    ax.tick_params(axis='y',labelsize=5.2,pad=1.3)
    ax.set_xlabel(r'Population dispersal $D_N$',fontsize=6.5)
    ax.set_ylabel('Terminal core',fontsize=6.5,labelpad=2)
    (out_dir/'TERMINAL_CORE_COUNTS.json').write_text(json.dumps(rows,indent=2))
    save_panel(fig,out_dir,'panel_c')


def compose_figure5(out_dir: Path):
    """Three overview panels above two local branch sections, at manuscript width."""
    def rgb(h):return tuple(int(h[i:i+2],16)/255 for i in (1,3,5))
    ink=rgb('#252B30');src={k:fitz.open(out_dir/f'panel_{k}.pdf') for k in 'abcde'}
    local=fitz.open(out_dir/'local_context.pdf');lh=local[0].rect.height
    sizes={k:(src[k][0].rect.width,src[k][0].rect.height) for k in src}
    m,pad,gap,G,title=5,5,4,5,9
    inner_w=sum(sizes[k][0] for k in 'abc')+gap*2
    bw=inner_w+2*pad;th=title+TOP_H*72+2*pad;bh=title+lh+BOT_H*72+2*pad
    W=bw+2*m;H=2*m+th+G+bh
    doc=fitz.open();page=doc.new_page(width=W,height=H)
    yT=m;yB=m+th+G
    for y,h,col in [(yT,th,'#EDF3F8'),(yB,bh,'#F5F2EC')]:
        page.draw_rect(fitz.Rect(m,y,m+bw,y+h),color=None,fill=rgb(col),radius=.03,overlay=False)
    page.insert_text((m+pad+2,yT+pad+5),'Spatial network, persistence and terminal-core selection',fontname='Helvetica-Bold',fontsize=7.5,color=ink)
    page.insert_text((m+pad+2,yB+pad+5),'Local pattern redistribution and branch reconnection',fontname='Helvetica-Bold',fontsize=7.5,color=ink)
    y=yT+pad+title;x=m+pad
    for k in 'abc':
        w,h=sizes[k];page.show_pdf_page(fitz.Rect(x,y,x+w,y+h),src[k],0)
        page.insert_text((x+2,y+10),k,fontname='Helvetica-Bold',fontsize=10.5,color=ink)
        x+=w+gap
    yc=yB+pad+title
    page.show_pdf_page(fitz.Rect(m+pad,yc,m+pad+inner_w,yc+lh),local,0)
    y=yc+lh
    for k,x in [('d',m+pad),('e',m+pad+inner_w-sizes['e'][0])]:
        w,h=sizes[k];page.show_pdf_page(fitz.Rect(x,y,x+w,y+h),src[k],0)
        page.insert_text((x+2,y+10),k,fontname='Helvetica-Bold',fontsize=10.5,color=ink)
    doc.save(out_dir/'Figure_5.pdf');page.get_pixmap(dpi=300).save(out_dir/'Figure_5.png')
    (out_dir/'Figure_5.svg').write_text(page.get_svg_image(text_as_path=False))
    page.get_pixmap(dpi=300,clip=fitz.Rect(0,yB,W,H)).save(out_dir/'DETAIL.png')
    doc.close()
    print(f'Figure 5: {W/72*25.4:.1f} x {H/72*25.4:.1f} mm')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path,
                   required=True)
    args = p.parse_args()
    out_dir = args.output.resolve()
    render_panel_a(out_dir)
    render_panel_b(out_dir)
    render_local_context(out_dir)
    render_terminal_panel(out_dir)
    render_morse_panel(out_dir, 'd', -1)
    render_morse_panel(out_dir, 'e', +1)
    compose_figure5(out_dir)


if __name__ == '__main__':
    main()
