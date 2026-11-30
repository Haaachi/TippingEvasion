"""Figure 1b: conceptual bifurcation panel (schematic geometry, not computed equilibria).

Source: Current/Figures/Figure_1_panels/render_bifurcation.py (2026-10-08), with the edits applied by
figures/redraw_figure1_five.py for the manuscript figure (boxed axes, font sizes, 'Mortality theta', panel fill)
and the manuscript palette. Pattern line styles refer to full-network stability.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,Rectangle
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
import fig1_style as st

OUT=None   # set by render_fig1.py
BLUE=st.PURPLE;TEAL=st.TEAL;GRAY=st.GRAY;INK=st.INK;EDGE='#C9CDCC';LEADER='#C9CDCC'
POS=np.array([[-.12,.05],[.26,.19],[-.40,-.08],[-.02,.47],[.5,.49],[.7,.11],
              [.53,-.35],[.15,-.52],[-.25,-.52],[-.66,-.4],[-.77,.05],[-.53,.48],[-.18,.78]])
EDGES=[(0,1),(0,2),(0,3),(0,7),(1,4),(1,5),(1,6),(2,8),(2,9),(2,10),
       (3,11),(3,12),(4,12),(5,6),(6,7),(7,8),(9,10),(10,11)]
CMAP=LinearSegmentedColormap.from_list('population',['#FFFFFF','#F6E6D0','#E7B173','#CD7A29','#A94F0B'])

def bezier(*points,n=301):
    p=np.array(points,float);t=np.linspace(0,1,n)[:,None]
    return (1-t)**3*p[0]+3*(1-t)**2*t*p[1]+3*(1-t)*t*t*p[2]+t**3*p[3]

def main(end_label=r'$\theta_E$'):
    # Parent stamps the panel letter in the reserved upper 4 mm.
    # All branch paths, guide locations and scientific glyph values are inherited.
    fig=plt.figure(figsize=(87/25.4,72/25.4),dpi=300,facecolor='white')
    ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    labels=[];leaders=[];glyphs=[]
    def text(x,y,s,size=8.2,**kwargs):
        t=ax.text(x,y,s,fontsize=size,color=kwargs.pop('color',INK),**kwargs)
        labels.append(t);return t
    def arrow(start,end,color=INK,lw=.75,style='-|>',scale=7,**kwargs):
        p=FancyArrowPatch(start,end,arrowstyle=style,mutation_scale=scale,lw=lw,
                          color=color,shrinkA=0,shrinkB=0,**kwargs);ax.add_patch(p);return p
    def network(center,values,label,small=False):
        size=np.array([.072,.055])*(.83 if small else 1.)
        xy=POS*size+np.array(center)
        for i,j in EDGES:ax.plot(xy[[i,j],0],xy[[i,j],1],color=EDGE,lw=.45,zorder=7)
        ax.scatter(xy[:,0],xy[:,1],s=13 if not small else 11,c=CMAP(values),
                   edgecolors='#294C48',linewidths=.75,zorder=8)
        y=center[1]-(.061 if small else .066)
        text(center[0]-.002,y,label,ha='center',va='top',size=8)
        glyphs.append(dict(label=label,center=list(center),values=list(values),
                           nodes=xy.tolist(),edge_count=len(EDGES)))
    def leader(start,end):
        line,=ax.plot([start[0],end[0]],[start[1],end[1]],color=LEADER,lw=.55,zorder=2)
        leaders.append(line)

    ox,oy,sx,sy=.143,1-60/72,.805,.595
    X=lambda x:ox+sx*np.asarray(x)
    Y=lambda y:oy+sy*np.asarray(y)
    T,H,E=.25,.47,.88
    h=.27
    upper=lambda x:h+.40*np.sqrt(np.maximum(0,1-np.asarray(x)/H))
    low=lambda x:h-.235*np.sqrt(np.maximum(0,1-np.asarray(x)/H))
    yT=float(upper(T))
    # One connected patterned family. Alternate stable segments and saddle
    # returns meet at folds; arrows are dynamics, never equilibrium connectors.
    interior_fold=np.array([.43,.64])
    middle_left_fold=np.array([.31,.72])
    middle_right_fold=np.array([.69,.79])
    left_fold=np.array([.55,.86])
    primary=bezier((T,yT),(.35,yT+.03),(.43,.61),interior_fold)
    connector=bezier(interior_fold,(.43,.69),(.31,.67),middle_left_fold)
    middle=bezier(middle_left_fold,(.31,.78),(.69,.70),middle_right_fold)
    middle_tail=bezier(middle_right_fold,(.69,.82),(.55,.83),left_fold)
    high1=bezier(left_fold,(.55,.99),(.68,1.01),(.76,.88))
    high2=bezier((.76,.88),(.825,.75),(E,.61),(E,.395))
    high=np.vstack([high1,high2[1:]])
    # Schematic return of the patterned saddle branch to the lower
    # homogeneous branch; keep it separate from the extinction equilibrium.
    tail1=bezier((E,.395),(E,.25),(.795,.20),(.70,.165))
    lower_join=np.array([.30,float(low(.30))])
    tail2=bezier(tail1[-1],(.55,.15),(.36,.12),lower_join)
    tail=np.vstack([tail1,tail2[1:]])
    assert np.isclose(tail[-1,1],low(tail[-1,0]))
    connected=[primary,connector,middle,middle_tail,high,tail]
    assert all(np.allclose(a[-1],b[0]) for a,b in zip(connected,connected[1:]))
    transitions=[(tuple(interior_fold),(.43,float(np.interp(.43,middle[:,0],middle[:,1])))),
                 (tuple(middle_right_fold),(.69,float(np.interp(.69,high[:,0],high[:,1]))))]

    ax.add_patch(Rectangle((X(H),oy),X(E)-X(H),Y(.975)-oy,
                          facecolor='#F1F5F3',edgecolor='none',zorder=0))
    ax.plot([ox,X(1.04),X(1.04),ox,ox],[oy,oy,Y(1.00),Y(1.00),oy],color=INK,lw=.75,zorder=2)
    # The extinction equilibrium is distinct from the nonzero dashed branches.
    ax.plot(X([0,1.018]),[oy,oy],color=GRAY,lw=1.1,zorder=3)

    for a,b,style in [(0,T,'-'),(T,H,(0,(3.4,2.5)))]:
        xx=np.linspace(a,b,401);ax.plot(X(xx),Y(upper(xx)),color=GRAY,lw=1.25,ls=style,zorder=4)
    xx=np.linspace(0,H,501);ax.plot(X(xx),Y(low(xx)),color=GRAY,lw=1.1,ls=(0,(3.4,2.5)),zorder=3)
    ax.plot(X(primary[:,0]),Y(primary[:,1]),color=TEAL,lw=1.65,zorder=5)
    ax.plot(X(connector[:,0]),Y(connector[:,1]),color=TEAL,lw=1.0,ls=(0,(3.4,2.5)),zorder=4)
    ax.plot(X(high[:,0]),Y(high[:,1]),color=TEAL,lw=1.65,zorder=5)
    ax.plot(X(tail[:,0]),Y(tail[:,1]),color=TEAL,lw=1.0,ls=(0,(3.4,2.5)),zorder=4)

    ax.plot(X(middle[:,0]),Y(middle[:,1]),color=BLUE,lw=1.45,zorder=4)
    ax.plot(X(middle_tail[:,0]),Y(middle_tail[:,1]),color=BLUE,lw=.95,
            ls=(0,(3.4,2.5)),zorder=3)
    for j,(start,end) in enumerate(transitions):
        arrow((X(start[0]),Y(start[1])+.004),(X(end[0]),Y(end[1])-.004),
              color='#52666B',lw=.8,scale=6,style='->',
              connectionstyle=f'arc3,rad={-.18 if j==0 else .18}',zorder=9)

    for x,y,mark,name,col in [(T,yT,'o',r'$\theta_T$',TEAL),
                             (H,h,'s',r'$\theta_H$',GRAY),
                             (E,.395,'s',end_label,TEAL)]:
        ax.plot([X(x),X(x)],[oy,Y(y)],lw=.6,color=col,ls=(0,(1,2.7)),zorder=2)
        ax.scatter([X(x)],[Y(y)],s=12,marker=mark,c=col,zorder=6)
        text(X(x),oy-.028,name,size=9.2,ha='center',va='top')


    # Three living configurations retain exactly the same node layout and edges.
    centers=[(.228,.897),(.526,.897),(.821,.897)]
    anchors=[]
    xg=(centers[0][0]-ox)/sx;anchors.append((centers[0][0],float(Y(upper(xg)))))
    for (cx,cy),curve in zip(centers[1:],[middle,high]):
        xg=(cx-ox)/sx;anchors.append((cx,float(Y(np.interp(xg,curve[:,0],curve[:,1])))))
    homogeneous=np.full(13,float(upper((centers[0][0]-ox)/sx)))
    patterned=np.array([.89,.23,.10,.56,.08,.11,.77,.14,.07,.48,.12,.61,.08])
    localized=np.full(13,.06);localized[0]=float(np.interp((centers[2][0]-ox)/sx,high[:,0],high[:,1]))
    for center,values,label,anchor in zip(centers,[homogeneous,patterned,localized],
                                          ['Homogeneous','Patterned','Localized'],anchors):
        network(center,values,label)
        leader((center[0],.792),(anchor[0],anchor[1]+.009))

    # An empty network belongs to the zero-population state beyond the endpoint,
    # not to the dashed positive-population branch terminating at the fold.
    extinct_center=(.927,.288)
    network(extinct_center,np.zeros(13),'Extinct',small=True)
    leader((extinct_center[0],.204),(extinct_center[0],oy+.006))

    text(X((H+E)/2),Y(.092),'Evasion',color=TEAL,size=8.2,ha='center',va='center')
    ax.plot(X([H+.01,E-.01]),[Y(.039),Y(.039)],color=TEAL,lw=.65,zorder=2)
    ax.plot([X(H+.01)]*2,Y([.032,.046]),color=TEAL,lw=.65)
    ax.plot([X(E-.01)]*2,Y([.032,.046]),color=TEAL,lw=.65)

    text(.071,.48,r'Maximum population density, $N_{\max}$',size=9.2,rotation=90,
         ha='center',va='center')
    text(.554,1-69/72,r'Mortality $\theta$',size=9.2,ha='center',va='center')
    text(ox-.015,oy,'0',size=7.8,ha='right',va='center')
    for yy,style,label in [(.350,'-','Stable'),(.290,(0,(3.4,2.5)),'Unstable')]:
        ax.plot([.166,.213],[yy,yy],color=INK,lw=1.2,ls=style,zorder=4)
        text(.225,yy,label,size=8.2,va='center')

    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    boxes=[t.get_window_extent(renderer) for t in labels]
    collisions=[];outside=[]
    for i,bb in enumerate(boxes):
        if not fig.bbox.contains(bb.x0,bb.y0) or not fig.bbox.contains(bb.x1,bb.y1):outside.append(labels[i].get_text())
        for j in range(i):
            if bb.overlaps(boxes[j]):collisions.append([labels[i].get_text(),labels[j].get_text()])
    assert not collisions and not outside,dict(collisions=collisions,outside=outside)
    for ext in ['png','pdf','svg']:
        fig.savefig(OUT/f'b.{ext}',dpi=300,transparent=False,facecolor='white')
    plt.close(fig)
    png=Image.open(OUT/'b.png').convert('RGBA')
    assert png.getextrema()[3]==(255,255)
    assert np.all(localized[np.arange(13)!=0]>0) and np.count_nonzero(localized>.1)==1
    assert np.all(glyphs[-1]['values']==np.zeros(13))
    notes=dict(date='2026-10-08',type='conceptual schematic, arbitrary geometry, no numerical equilibria',
        title_present=False,schematic_word_present=False,x_axis='Mortality theta',
        y_axis='Peak local population density, N_max=max_i N_i',
        thresholds=dict(T=T,H=H,E=E,units='arbitrary illustration only'),
        stability='Teal solid/dashed: full-network stable/unstable patterns. Grey upper homogeneous branch is solid before T and dashed from T to H; the latter interval is identified by thetaT and the shared solid/dashed key. Grey lower branch is unstable.',
        glyphs=glyphs,positions=POS.tolist(),edges=EDGES,
        stable_primary_pattern=primary.tolist(),unstable_connector=connector.tolist(),
        stable_high_pattern=high.tolist(),unstable_pattern_tail=tail.tolist(),
        internal_fold_callouts=False,jump_arrow=True,
        stable_coexisting_pattern=middle.tolist(),unstable_coexisting_pattern=middle_tail.tolist(),
        illustrative_transitions=transitions,font='Arial',math_font='STIX',
        label_collisions=collisions,outside_labels=outside,png_opaque=True,
        physical_size_mm=[87,72],dpi=300,pixel_size=list(png.size),
        source_geometry='Connected folded patterned family redrawn 2026-11-04; schematic geometry',
        patterned_family_connected=True,lower_homogeneous_reconnection=lower_join.tolist(),
        junctions=[a[-1].tolist() for a in connected[:-1]],
        font_sizes_pt=[9,8,7.5],panel_letter_embedded=False,top_panel_letter_space_mm=4,axis_baseline_top_mm=60,xlabel_center_top_mm=69,
        removed_redundant_labels=['Turing-unstable','Transition key'],
        line_encoding=dict(primary_pattern=dict(color=TEAL,stable_pt=1.65,unstable_pt=1.0),
                           secondary_pattern=dict(color=BLUE,stable_pt=1.45,unstable_pt=.95),
                           homogeneous_color=GRAY,stability_key='one neutral solid/dashed sample'),
        caveat='Representative coexisting patterned branches and possible fixed-pressure transitions, with a localized terminal state. Neither a universal branch topology nor a guarantee of access to the globally optimal boundary.')
    (OUT/'b_layout.json').write_text(json.dumps(notes,indent=2))
    print(json.dumps({k:notes[k] for k in ['title_present','x_axis','label_collisions','outside_labels','png_opaque','pixel_size']}))

