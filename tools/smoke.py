"""Small numerical checks across the solvers used in the chapter."""
from pathlib import Path
import argparse, json, platform, sys

p = argparse.ArgumentParser()
p.add_argument('--supplement', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
sys.path.insert(0, str(a.supplement.resolve()))
import numpy as np
import scipy
import matplotlib
import PIL
from scipy.sparse.linalg import spsolve
import transport_experiments as te
import cip_certification as cip
import convection_diffusion as cd
from halfplane_layer import exact
out = {'environment': {'python': platform.python_version(), 'platform': platform.platform(),
       'numpy': np.__version__, 'scipy': scipy.__version__,
       'matplotlib': matplotlib.__version__, 'Pillow': PIL.__version__}}
out['transport'] = te.checks()
out['cip'] = cip.checks()
out['convection_diffusion'] = {}
for eps in (1., .01, 0.):
    m, A, f, J = cd.assemble(4, eps, 0., patch=True)
    u = spsolve(A.tocsc(), f)
    err = float(np.max(np.abs(u - (1 + m['pts'][:, 0] + 2*m['pts'][:, 1]))))
    assert err < 1e-10
    out['convection_diffusion'][str(eps)] = err
pts = np.array([[.1, .51], [.5, .4], [.9, .6]])
u, g = exact(pts, .01, order=48)
v, h = exact(pts, .01, order=96)
out['kernel_value_change'] = float(np.max(np.abs(u-v)))
out['kernel_gradient_change'] = float(np.max(np.abs(g-h)))
assert out['kernel_value_change'] < 1e-10 and out['kernel_gradient_change'] < 1e-8
sys.path.insert(0, str(a.supplement.resolve() / 'curved_certification'))
from run_certification import load, recovery
from residual_minimization import least_squares, patch_field
m, u = load(.01, 'uniform', 0)
loc, z, res, seconds = least_squares(m, .01, patch=True)
nodes = np.r_[m['pts'], m['pts'][m['edges']].mean(axis=1)]
err = float(np.max(np.abs(z-patch_field(nodes)[0])))
assert err < 1e-9 and res < 1e-10
_, edge = recovery(m, patch_field(m['pts'])[0])
recerr = float(np.max(np.abs(edge-patch_field(m['pts'][m['edges']].mean(axis=1))[0])))
assert recerr < 1e-10
out['curved_quadratic_patch'] = {'solution_error': err, 'algebraic_residual': res, 'recovery_error': recerr}
data = json.loads((a.supplement/'curved_certification/adaptive_results.json').read_text())
out['saved_certificate_summary'] = []
for eps in (.01, 1e-8):
    row = [r for r in data['rows'] if r['eps'] == eps][-1]
    assert row['certified_half'] == (row['theta'] <= 1/3)
    assert row['lower'] <= row['base_error'] <= row['upper']
    out['saved_certificate_summary'].append({key: row[key] for key in ('eps', 'dofs', 'theta', 'certified_half')})
a.output.write_text(json.dumps(out, indent=2)+'\n')
print(json.dumps(out, indent=2))
print('Smoke checks passed.')
