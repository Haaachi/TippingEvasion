"""Re-render selected figures from archived inputs, without running ODE histories.

python code/reproduce_figures.py --figures 2 3 4 5 6 --output /chosen/output
Figure 1 is drawn from its schematics and the retained trajectory vector (no ODE);
the Word image remains the author-edited version. A temporary workspace prevents changes to archived data.
"""
from pathlib import Path
import argparse, json, os, shutil, subprocess, sys, tempfile
from data_access import Archive, PACKAGE
sys.path.insert(0, str(PACKAGE/"code/plots"))
from export_panels import copy_panel, export_author_panels

STEPS={1:['update_fig1_panel_b.py'],2:['render_fig2_panels.py','render_fig2_size.py','compose_fig2.py'],
       3:['render_fig3_schematic.py','render_fig3_panels.py','compose_fig3.py'],
       4:['render_fig4.py','compose_fig4.py'],
       5:['render_fig5.py'],6:['render_fig6.py']}

def main():
    p=argparse.ArgumentParser();p.add_argument('--figures',nargs='+',type=int,choices=range(1,7),default=[2,3,4,5,6]);p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    inp=json.loads((PACKAGE/'data/FIGURE_INPUTS.json').read_text()) if any(i<=4 for i in a.figures) else {}
    archive=Archive() if inp else None
    with tempfile.TemporaryDirectory(prefix='tipping-figures-') as tmp:
        work=Path(tmp);env=dict(os.environ,TIPPING_FIGURE_WORK=tmp,MPLCONFIGDIR=str(work/'mpl'),MPLBACKEND='Agg',OPENBLAS_NUM_THREADS='1')
        fg=work/'Computation/campaigns/paper_closure_12h_20261014/figures'
        for i in sorted(set(a.figures)):
            if i in (1,5,6):
                target=out/f'Figure_{i}';target.mkdir(exist_ok=True)
                for script in STEPS[i]:
                    subprocess.run([sys.executable,str(PACKAGE/'code/plots'/script),'--output',str(target)],env=env,cwd=work,check=True)
                if i == 1:
                    export_author_panels(target/'Figure_1.png', target/'panels')
                else:
                    for letter in ('abcde' if i == 5 else 'abcdef'):
                        copy_panel(target/f'panel_{letter}', target/'panels', f'Figure_{i}_{letter}')
                    if i == 5:
                        copy_panel(target/'local_context', target/'panels', 'Figure_5_local_context')
                continue
            for source in inp[str(i)]:archive.extract(source,work/source)
            (fg/f'Figure_{i}/square_panels').mkdir(parents=True,exist_ok=True)
            for script in STEPS[i]:
                print(f'Figure {i}: {script}',flush=True)
                subprocess.run([sys.executable,str(PACKAGE/'code/plots'/script)],env=env,cwd=work,check=True)
            target=out/f'Figure_{i}';target.mkdir(exist_ok=True)
            for ext in ['png','pdf','svg']:shutil.copy2(fg/f'Figure_{i}/Figure_{i}.{ext}',target/f'Figure_{i}.{ext}')
            mapping = dict(zip('abcdef', 'abcdef')) if i == 2 else dict(zip('abcd', 'abcd')) if i == 3 else {'main_a':'a', 'main_b':'b', 'd':'c', 'e':'d', 'probability':'e', 'degree':'f'}
            for original, letter in mapping.items():
                copy_panel(fg/f'Figure_{i}/square_panels/Figure_{i}_{original}', target/'panels', f'Figure_{i}_{letter}')
            if i == 2:
                shutil.copy2(fg/'Figure_2/square_panels/Figure_2_family_summary.json', target/'Figure_2_family_summary.json')
                for key in ['styles', 'families']:
                    copy_panel(fg/f'Figure_2/square_panels/Figure_2_legend_{key}', target/'panels', f'Figure_2_legend_{key}')
            if i == 4:
                copy_panel(fg/'Figure_4/square_panels/Figure_4_f', target/'pending_supplementary', 'thresholds_and_selection')
                for original, letter in [('b','a'), ('c','b')]:
                    copy_panel(fg/f'Figure_4/square_panels/Figure_4_{original}', target/'Figure_S5/panels', f'Figure_S5_{letter}')
                for ext in ['png', 'pdf', 'svg']:
                    shutil.copy2(fg/'Figure_4'/f'Figure_S5.{ext}', target/f'Figure_S5.{ext}')
    print(f'Figures exported to {out}',flush=True)

if __name__=='__main__':main()
