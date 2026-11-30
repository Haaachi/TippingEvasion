"""Audit observed hub selection and onset polarity; no new ODE histories.
Counts are not replaced by a theoretical probability. Wilson intervals assume
independent sampled histories within each fixed dispersal/protocol slice.
"""
import json,sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'code'))
from data_access import Archive
SOURCE='Computation/campaigns/paper_closure_12h_20261014/analysis/star_accessibility/interactive/HISTORY_INPUTS.json'
def main():
 archive=Archive();H=archive.json(SOURCE);rows=[]
 for s in H['slices']:
  hs=s['histories'];n=len(hs)
  if s['DN']>.25 or n<2:continue
  count=sum(h['final_core_type']=='hub' for h in hs);ci=binomtest(count,n).proportion_ci(method='wilson');contingency={}
  for h in hs:
   N=np.asarray(h['states'])[:,:5];j=np.flatnonzero(np.ptp(N,axis=1)/np.maximum(N.mean(1),1e-12)>1e-3)[0]
   sign='positive' if 4*N[j,0]-N[j,1:].sum()>0 else 'negative'
   key=sign+'_'+h['final_core_type'];contingency[key]=contingency.get(key,0)+1
  rows.append(dict(DN=s['DN'],hub_count=count,n=n,probability=count/n,wilson95=[float(ci.low),float(ci.high)],binomial_p_against_half=float(binomtest(count,n,.5).pvalue),onset_polarity_terminal_counts=contingency,history_ids=[h['history_id'] for h in hs],protocols=[h['protocol'] for h in hs]))
 out=ROOT/'data/derived/figure4_layout/selection_probability_legacy.json'
 out.write_text(json.dumps(dict(source=SOURCE,rows=rows,reference_probability=.5,reference_scope='Equal-sign weak-dispersal linear-onset benchmark under sign-symmetric infinitesimal perturbations; not substituted for observed terminal counts.',statistical_scope='Pointwise Wilson 95% intervals, treating distinct seeds as independent within each slice. Seeds paired across dispersal; numerical protocols vary across slices.',new_ODE=False),indent=2)+'\n')
 print('Saved',len(rows),'slices',sum(x['n'] for x in rows),'histories')
if __name__=='__main__':main()
