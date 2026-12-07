"""Reproduce separate publication artwork from the saved experiment results.

Run with Python, NumPy, Matplotlib, and Pillow; no finite element solves required.
Every curve has a marker/line identity that survives monochrome reproduction.
The figures distinguish the field error from the weighted graph error.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'figures'
OUT.mkdir(exist_ok=True)
OLD = json.loads((HERE / 'results.json').read_text())
NEW = json.loads((HERE / 'cip_certification_results.json').read_text())
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral'],
    'mathtext.fontset': 'stix', 'font.size': 10,
    'axes.labelsize': 11, 'axes.titlesize': 11, 'legend.fontsize': 9,
    'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'lines.linewidth': 1.5, 'lines.markersize': 5,
    'axes.linewidth': .7, 'ps.fonttype': 42, 'pdf.fonttype': 42,
    'legend.framealpha': 1, 'legend.edgecolor': 'white',
    'savefig.facecolor': 'white',
})
COLORS = ['#00699b', '#a94419', '#376c35', '#78489a']
STYLES = [('-', 'o'), ('--', 's'), ('-.', '^'), ((0, (5, 2, 1, 2, 1, 2)), 'D')]

def curve(ax, x, y, index, label, bw):
    ls, marker = STYLES[index]
    ax.plot(x, y, color='black' if bw else COLORS[index],
            linestyle=ls, marker=marker, markerfacecolor='white',
            markeredgewidth=1, label=label)

def setup(ax, ticks, logy=False):
    ax.set_xscale('log', base=2)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    if logy:
        ax.set_yscale('log')
    ax.grid(which='major', color='.88', linewidth=.6)
    ax.set_axisbelow(True)

def export(fig, number, bw):
    stem = OUT / f'Fig{number}{"BW" if bw else "Color"}'
    # Fixed physical size; constrained layout keeps labels inside the canvas.
    fig.savefig(stem.with_suffix('.tif'), dpi=600,
                pil_kwargs={'compression': 'tiff_lzw'})
    with Image.open(stem.with_suffix('.tif')) as image:
        converted = image.convert('L' if bw else 'RGB')
        converted.save(stem.with_suffix('.tif'), dpi=(600, 600), compression='tiff_lzw')
    fig.savefig(stem.with_suffix('.eps'), dpi=600)
    plt.close(fig)

for bw in (False, True):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.3), layout='constrained')
    for j, ax in enumerate(axes):
        for i, k in enumerate((2, 8, 16)):
            rows = sorted([r for r in OLD['scalar'] if r['k'] == k and 'q0' in r], key=lambda r:r['n'])
            curve(ax, [r['n']/k for r in rows], [r[f'q{j}'] for r in rows], i, f'$k={k}$', bw)
        ax.axhline(1, color='black', linestyle=':', linewidth=1.2, label='$q=1$')
        setup(ax, [.5, 2, 8, 32, 128])
        ax.set(xlabel='$N/k$', ylabel=f'$q_{j}$', ylim=(0, 1.5),
               title=['(a) Field and trace', '(b) Weighted graph'][j])
        ax.legend(loc='upper right')
    export(fig, 1, bw)

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.4), layout='constrained')
    for i,k in enumerate((2,8)):
        rows=sorted([r for r in NEW['runs'] if r['mu']==1 and r['k']==k],key=lambda r:r['n'])
        n=np.array([r['n'] for r in rows])
        curve(axes[0],n,[r['majorant']/r['l2'] for r in rows],i,f'$k={k}$',bw)
        eta=[np.sqrt(np.sqrt(2)/r['n']*r['residualsq']+r['inflowsq']+r['penalty']) for r in rows]
        curve(axes[1],n,[a/r['E1'] for a,r in zip(eta,rows)],i,f'$k={k}$',bw)
    for j,ax in enumerate(axes):
        setup(ax,[4,8,16,32,64,128,256],logy=(j==0))
        ax.set_xlabel('$N$');ax.legend(loc='upper left' if j==0 else 'lower right')
    axes[0].set(ylabel=r'$M(u_N)/\|u-u_N\|$',title='(a) Direct bound / field error')
    axes[1].set(ylabel=r'$\eta_N/E_{h,1}(u-u_N)$',title='(b) Indicator / weighted graph error',ylim=(.8,1.4))
    axes[1].axhline(1,color='black',linestyle=':',linewidth=1)
    export(fig,2,bw)

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.7), layout='constrained')
    ax=axes[0]
    for i,(k,key,label) in enumerate(((2,'theta','Fine-mesh CIP, $k=2$'),(2,'recovered_theta','Reconstructed, $k=2$'),
                                     (8,'theta','Fine-mesh CIP, $k=8$'),(8,'recovered_theta','Reconstructed, $k=8$'))):
        rows=sorted([r for r in NEW['certificates'] if r['mu']==1 and r['k']==k],key=lambda r:r['n'])
        curve(ax,[r['n'] for r in rows],[r[key] for r in rows],i,label,bw)
    ax.axhline(1/3,color='black',linestyle=':',linewidth=1.2)
    ax.text(8.5,.38,r'$\theta=1/3$',fontsize=9,va='bottom')
    setup(ax,[8,16,32,64,128,256],logy=True)
    ax.set(xlabel='Auxiliary $N$',ylabel=r'$\Delta/d$',ylim=(.006,20),title='(a) Relative defect')
    ax.legend(loc='lower left',fontsize=8)
    ax=axes[1]
    rows=sorted([r for r in NEW['certificates'] if r['mu']==1 and r['k']==2],key=lambda r:r['n'])
    for i,(key,label) in enumerate((('recovered_lower','Lower bound'),('recovered_upper','Upper bound'))):
        curve(ax,[r['n'] for r in rows],[r[key] for r in rows],i,label,bw)
    ax.axhline(rows[0]['base_error'],color='black',linestyle=':',label='Exact coarse error')
    setup(ax,[8,16,32,64,128])
    ax.set(xlabel='Auxiliary $N$',ylabel='Error enclosure',ylim=(0,1.2),title='(b) Reconstructed-field bounds')
    ax.legend(loc='upper right')
    export(fig,3,bw)
import runpy
runpy.run_path(str(HERE / 'MakeLayerFigure.py'), run_name='__main__')
runpy.run_path(str(HERE / 'MakeCurvedLayerFigure.py'), run_name='__main__')
runpy.run_path(str(HERE / 'MakeResidualFigure.py'), run_name='__main__')
print('Created production artwork for Figures 1-6.')
