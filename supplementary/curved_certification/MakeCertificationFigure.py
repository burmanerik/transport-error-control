from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
cip=json.loads((R/'certification_results.json').read_text())['rows']
ls=json.loads((R/'least_squares_results.json').read_text())['rows']
ad=json.loads((R/'adaptive_results.json').read_text())['rows']
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix','font.size':11,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(9,4.6))
for ax,eps,title in zip(axes,[.01,1e-8],['Smooth narrow layer, $\\varepsilon=10^{-2}$','Unresolved sharp layer, $\\varepsilon=10^{-8}$']):
 sets=[[r for r in cip if r['eps']==eps and r['mode']=='uniform' and r['field']=='CIP'],[r for r in cip if r['eps']==eps and r['mode']=='uniform' and r['field']=='P2 recovery'],[r for r in ls if r['eps']==eps],[r for r in ad if r['eps']==eps]]
 for rows,sty,lab in zip(sets,[('-','o'),('--','s'),('-.','^'),(':','D')],['Enriched CIP','Local quadratic recovery','Quadratic residual minimization: uniform','Quadratic residual minimization: adaptive']):
  ax.loglog([r['dofs'] for r in rows],[r['theta'] for r in rows],linestyle=sty[0],marker=sty[1],markersize=4,markerfacecolor='white',color='black',linewidth=1.4,label=lab)
 ax.axhline(1/3,color='.4',linestyle='--',linewidth=1)
 ax.text(360,.36,'Half-contraction threshold',fontsize=9,color='.25')
 ax.set(title=title,xlabel='Unknowns in auxiliary global solve',ylabel='$\\Delta/\\|v-u_H\\|$',ylim=(.18,80))
 ax.grid(which='major',color='.9');ax.set_axisbelow(True)
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,fontsize=10,frameon=False)
fig.subplots_adjust(left=.075,right=.985,top=.91,bottom=.26,wspace=.25)
fig.savefig(R/'certification_comparison.png',dpi=180)
fig.savefig(R/'certification_comparison.svg')
