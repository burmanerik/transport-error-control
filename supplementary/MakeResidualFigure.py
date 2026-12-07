"""Publication-size black-and-white schematic for Figure 6."""
from pathlib import Path
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'figures'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'stix',
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
fig = plt.figure(figsize=(7, 7.1), facecolor='white')
ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 7), ylim=(0, 7.1)); ax.axis('off')
def txt(x,y,s,size=10,bold=False,ha='left'):
    ax.text(x,y,s,fontsize=size,fontweight='bold' if bold else 'normal',ha=ha,va='center')
def box(y,h,dash=False):
    ax.add_patch(FancyBboxPatch((.12,y),6.76,h,boxstyle='round,pad=0.01,rounding_size=.05',
        facecolor='white',edgecolor='black',linewidth=1,linestyle=(0,(4,3)) if dash else '-'))
def arrow(y,dash=False):
    ax.add_patch(FancyArrowPatch((2.7,y),(3.4,y),arrowstyle='-|>',mutation_scale=11,
        color='black',linewidth=1.1,linestyle=(0,(4,3)) if dash else '-'))

txt(.15,6.90,'Residual measures and the error they control',13,True)
txt(.15,6.56,r'$e=u-u_H,\quad R_H=f-Lu_H,\quad b_H=g-u_H|_{\Gamma_-}$',12)

box(4.75,1.55)
txt(.30,6.05,'1  Direct residual bound: inexpensive but potentially conservative',10,True)
txt(.30,5.64,r'$M(u_H)=\rho_{\min}^{-1/2}\left(\kappa^{-2}\Vert R_H\Vert_\rho^2'
    r'+\kappa^{-1}\Vert b_H\Vert_{\rho,-}^2\right)^{1/2}$',13)
txt(.30,5.20,'Continuous stability',10); arrow(5.20)
txt(3.62,5.20,r'$\Vert e\Vert_{L^2}\leq M(u_H)$',16)
txt(.30,4.92,r'A priori comparison for $H^{1+s}$ solutions: order $H^s$ instead of $H^{s+1/2}$.',9)

box(2.80,1.74,True)
txt(.30,4.30,'2  Mesh-weighted residual: sharp graph scaling under saturation',10,True)
txt(.30,3.90,r'$\eta_H^2=\sum_T H_T\Vert R_H\Vert_T^2'
    r'+\Vert |\beta\cdot n|^{1/2}b_H\Vert_{\Gamma_-}^2+j_H(u_H,u_H)$',12)
txt(.30,3.44,'Saturation + discrete stability',9); arrow(3.44,True)
txt(3.62,3.44,r'$E_{h,1}(e)\leq\frac{C}{1-\delta}\eta_H$',16)
txt(.30,3.04,r'Order $H^{s+1/2}$: matches the a priori graph-error rate ($0<s\leq1$).',9.5)

box(.95,1.64)
txt(.30,2.34,'3  Ideal dual norm: exact field-error control',10,True)
txt(.30,1.96,r'$D_H=\Vert\mathcal{R}_H\Vert_{V\prime}'
    r'=\sup_{0\ne w\in V}\frac{|\mathcal{R}_H(w)|}{\Vert L^*w\Vert_{L^2}}$',14)
txt(.30,1.48,'Ideal adjoint test norm',10); arrow(1.48)
txt(3.62,1.48,r'$\Vert e\Vert_{L^2}=D_H\leq M(u_H)$',15)
txt(.30,1.13,'The complete residual includes inflow; evaluating its dual norm costs more.',9)

txt(.15,.69,'The continuous negative-half norm supplies a one-sided link:',10,True)
txt(.15,.32,r'$\Vert R_H\Vert_{(H_{00}^{1/2})\prime}'
    r'\leq C\left(\sum_T H_T\Vert R_H\Vert_T^2+j_H(u_H,u_H)\right)^{1/2}\leq C\eta_H$',13)

OUT.mkdir(exist_ok=True)
fig.savefig(OUT/'Fig6BW.pdf')
fig.savefig(OUT/'Fig6BW.eps')
buf=io.BytesIO(); fig.savefig(buf,format='png',dpi=600); buf.seek(0)
with Image.open(buf) as im:
    im.convert('L').save(OUT/'Fig6BW.tif',compression='tiff_lzw',dpi=(600,600))
# Online artwork retains the same line patterns and adds colored box borders.
boxes=[p for p in ax.patches if isinstance(p,FancyBboxPatch)]
for p,color in zip(boxes,['#285777','#8a4b10','#376647']):p.set_edgecolor(color)
fig.savefig(OUT/'Fig6Color.eps')
buf=io.BytesIO(); fig.savefig(buf,format='png',dpi=600); buf.seek(0)
with Image.open(buf) as im:
    im.convert('RGB').save(OUT/'Fig6Color.tif',compression='tiff_lzw',dpi=(600,600))
plt.close(fig)
print('Created Figure 6: BW PDF, BW/Color EPS and 600-dpi TIFF variants.')
