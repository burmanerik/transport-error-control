"""Figure 5: curved-layer CIP computations, monochrome-safe curve identities."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from PIL import Image
HERE=Path(__file__).resolve().parent;OUT=HERE.parent/'figures'
data=json.loads((HERE/'curved_layer_results.json').read_text())['runs']
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix','font.size':9,'axes.titlesize':10,'axes.labelsize':10,'legend.fontsize':7.5,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42,'legend.framealpha':1.,'legend.edgecolor':'white'})
styles=[('-', 'o'),('--','s'),('-.','^'),(':','D')];colors=['#00699b','#a94419','#376c35','#78489a']
def rows(eps,mode):return sorted([r for r in data if r['eps']==eps and r['mode']==mode],key=lambda r:r['level'])
def curve(ax,x,y,i,label,bw):
 ls,m=styles[i];ax.plot(x,y,linestyle=ls,marker=m,markevery=max(1,len(x)//9),markersize=3.8,markerfacecolor='white',linewidth=1.2,color='black' if bw else colors[i],label=label)
for bw in [True,False]:
 fig,axes=plt.subplots(3,2,figsize=(7,8.5),layout='constrained')
 for ax,eps,letter in zip(axes[0],[.01,1e-8],['a','b']):
  rs=rows(eps,'adaptive');row=min(rs,key=lambda r:abs(r['dofs']-900));d=np.load(HERE/f'curved_{eps:g}_adaptive_{row["level"]}.npz')
  p=d['pts'];tr=d['tri'];mt=Triangulation(p[:,0],p[:,1],tr)
  img=ax.tripcolor(mt,d['u'],shading='gouraud',cmap='gray' if bw else 'coolwarm',vmin=-2.1,vmax=2.1,rasterized=True)
  ax.triplot(mt,color='.6' if bw else '.35',linewidth=.22)
  xx=np.linspace(0,1,250);ax.plot(xx,np.sqrt(1.5**2-xx**2)-1,'k--',linewidth=1.4)
  ax.set(xlim=(0,1),ylim=(0,1),xlabel='$x$',ylabel='$y$',aspect='equal',title=f'({letter}) Adaptive, $\\varepsilon={"10^{-2}" if eps==.01 else "10^{-8}"}$; {row["dofs"]} dofs')
  fig.colorbar(img,ax=ax,shrink=.85,pad=.02,label='$u_h$')
 ax=axes[1,0]
 for i,(eps,mode) in enumerate([(.01,'uniform'),(.01,'adaptive'),(1e-8,'uniform'),(1e-8,'adaptive')]):
  rs=rows(eps,mode);curve(ax,[r['dofs'] for r in rs],[r['l2'] for r in rs],i,('$10^{-2}$' if eps==.01 else '$10^{-8}$')+', '+mode,bw)
 ax.set(xscale='log',yscale='log',xlabel='Degrees of freedom',ylabel='$\\|u-u_h\\|_{L^2}$',title='(c) Field error versus space size',ylim=(.01,1.2));ax.legend(loc='upper right')
 for ax,mode,letter in [(axes[1,1],'uniform','d'),(axes[2,0],'adaptive','e')]:
  for i,(eps,key) in enumerate([(.01,'q0'),(.01,'q1'),(1e-8,'q0'),(1e-8,'q1')]):
   rs=[r for r in rows(eps,mode) if key in r]
   curve(ax,[r['dofs'] for r in rs],[r[key] for r in rs],i,('$10^{-2}$' if eps==.01 else '$10^{-8}$')+', $q_'+key[-1]+'$',bw)
  ax.axhline(1,color='.45',linewidth=.8);ax.set(xscale='log',xlabel='Fine-space degrees of freedom',ylabel='Common-norm error ratio',title=f'({letter}) Contraction, {mode}');ax.set_ylim((.25,1.26) if mode=='uniform' else (.6,1.5));ax.legend(ncol=2,loc='upper center')
 ax=axes[2,1]
 for i,(mode,key) in enumerate([('uniform','E0'),('adaptive','E0'),('uniform','E1'),('adaptive','E1')]):
  rs=rows(1e-8,mode);curve(ax,[r['dofs'] for r in rs],[r['eta']/r[key] for r in rs],i,mode+', $\\eta/E_{h,'+key[-1]+'}$',bw)
 ax.set(xscale='log',xlabel='Degrees of freedom',ylabel='Indicator / error',title='(f) Unresolved layer: two error norms',ylim=(.9,4.4));ax.legend(loc='upper right')
 for ax in axes[1:].ravel():ax.grid(color='.9',linewidth=.5);ax.set_axisbelow(True)
 stem=OUT/f'Fig5{"BW" if bw else "Color"}'
 fig.savefig(stem.with_suffix('.pdf'),dpi=600)
 fig.savefig(stem.with_suffix('.eps'),dpi=600)
 fig.savefig(stem.with_suffix('.tif'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
 with Image.open(stem.with_suffix('.tif')) as im:im.convert('L' if bw else 'RGB').save(stem.with_suffix('.tif'),dpi=(600,600),compression='tiff_lzw')
 fig.savefig(stem.with_suffix('.png'),dpi=150);plt.close(fig)
