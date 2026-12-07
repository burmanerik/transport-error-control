"""Generate Figure 4 from the saved convection--diffusion experiment data."""
from pathlib import Path
import json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator,LogFormatterMathtext
from PIL import Image
from halfplane_layer import exact
HERE=Path(__file__).resolve().parent
DATA=json.loads((HERE/'convection_diffusion_results.json').read_text())
OUT=HERE.parent/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix','font.size':10,'axes.titlesize':11,'axes.labelsize':11,'legend.fontsize':9,'xtick.labelsize':9,'ytick.labelsize':9,'lines.linewidth':1.4,'lines.markersize':4,'ps.fonttype':42,'pdf.fonttype':42})
styles=[('-', 'o'),('--','s'),('-.','^'),(':','D')];colors=['#00699b','#a94419','#376c35','#78489a']
x=np.linspace(0,1,251);y=np.linspace(0,1,251);xx,yy=np.meshgrid(x,y)
field=exact(np.stack([xx,yy],-1),.001,gradients=False)[0]
ys=np.linspace(0,1,1001)
for bw in [True,False]:
 fig,axs=plt.subplots(2,2,figsize=(7,6.5),layout='constrained')
 ax=axs[0,0]
 im=ax.pcolormesh(xx,yy,field,cmap='Greys' if bw else 'viridis',vmin=0,vmax=1,shading='auto',rasterized=True)
 cs=ax.contour(xx,yy,field,levels=[.1,.5,.9],colors=['.25','.5','.75'] if bw else ['white']*3,linestyles=['--','-',':'],linewidths=1.)
 ax.clabel(cs,fmt='%g',inline=True,fontsize=8)
 ax.set(xlabel='$x$',ylabel='$y$',title=r'(a) Exact layer, $\epsilon=10^{-3}$',xlim=(0,1),ylim=(.25,.75))
 fig.colorbar(im,ax=ax,fraction=.035,pad=.02,ticks=[0,.5,1],label=r'$u_\epsilon$')
 ax=axs[0,1]
 for i,ep in enumerate([1.,.01,.0001,0.]):
  val=exact(np.c_[np.full(len(ys),.5),ys],ep,gradients=False)[0]
  ax.plot(ys,val,color='black' if bw else colors[i],linestyle=styles[i][0],label=[r'$\epsilon=1$',r'$\epsilon=10^{-2}$',r'$\epsilon=10^{-4}$',r'$\epsilon=0$'][i])
 ax.set(xlabel='$y$',ylabel=r'$u_\epsilon(1/2,y)$',title='(b) The sharp transport limit',ylim=(-.04,1.04));ax.legend(loc='upper left',fontsize=8)
 ax=axs[1,0]
 for i,n in enumerate([16,32,64,128]):
  rows=sorted([r for r in DATA['runs'] if r['shift']==.125 and r['n']==n and r['eps']>0],key=lambda r:r['Pe'])
  ax.semilogx([r['Pe'] for r in rows],[r['eta']/r['E'] for r in rows],color='black' if bw else colors[i],linestyle=styles[i][0],marker=styles[i][1],markerfacecolor='white',label=f'$N={n}$')
 ax.axhline(1.,color='.5',linestyle=(0,(2,2)),linewidth=.8)
 ax.text(1.4,1.08,r'$\epsilon=0: 1$',fontsize=8)
 ax.set(xlabel=r'$\mathrm{Pe}=1/\epsilon$',ylabel=r'$\eta_\epsilon/E_{\epsilon,h}$',title='(c) Smooth-inflow companion',ylim=(0,5.9));ax.legend(loc='upper right',fontsize=8)
 ax=axs[1,1];rows=sorted([r for r in DATA['runs'] if r['shift']==.125 and r['n']==64 and r['eps']>0],key=lambda r:r['Pe'])
 for i,(label,vals) in enumerate([(r'$\sqrt{\epsilon}\,\|\nabla e\|$', [r['weighted_gradient_error'] for r in rows]),(r'$\|e\|$', [r['l2'] for r in rows]),(r'$E_{\epsilon,h}$', [r['E'] for r in rows]),(r'$\eta_\epsilon$', [r['eta'] for r in rows])]):
  ax.loglog([r['Pe'] for r in rows],vals,color='black' if bw else colors[i],linestyle=styles[i][0],marker=styles[i][1],markerfacecolor='white',label=label)
 ax.set(xlabel=r'$\mathrm{Pe}=1/\epsilon$',ylabel='Error and indicator',title=r'(d) The two error contributions, $N=64$',ylim=(3e-5,.15))
 ax.legend(loc='upper left',bbox_to_anchor=(.02,.57),fontsize=8,framealpha=1)
 for ax in axs.ravel()[1:]:ax.grid(color='.88',linewidth=.5);ax.set_axisbelow(True)
 for ax in axs[1,:]:ax.set_xticks([1,10,100,1000,10000,100000]);ax.xaxis.set_major_formatter(LogFormatterMathtext())
 stem=OUT/('Fig4BW' if bw else 'Fig4Color')
 if '--preview' in sys.argv:
  fig.savefig(stem.with_suffix('.pdf'));fig.savefig(stem.with_suffix('.png'),dpi=150)
 fig.savefig(stem.with_suffix('.eps'),dpi=600)
 fig.savefig(stem.with_suffix('.tif'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
 with Image.open(stem.with_suffix('.tif')) as im:im.convert('L' if bw else 'RGB').save(stem.with_suffix('.tif'),dpi=(600,600),compression='tiff_lzw')
 plt.close(fig)
print('Created convection--diffusion Figure 4.')
