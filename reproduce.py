#!/usr/bin/env python3
"""Run the chapter experiments in a copy, preserving the reference supplement."""
from pathlib import Path
import argparse, datetime, hashlib, json, os, shutil, subprocess, sys

ROOT = Path(__file__).resolve().parent


def verify():
    expected = json.loads((ROOT / 'REFERENCE_SHA256.json').read_text())
    actual = {str(p.relative_to(ROOT)) for p in (ROOT / 'supplementary').rglob('*')
              if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    if actual != set(expected):
        raise RuntimeError('Reference file inventory differs from the manifest')
    for name, digest in expected.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Reference file changed: ' + name)
    print(f'Verified {len(expected)} reference files.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['verify', 'smoke', 'figures', 'run', 'validate'])
    parser.add_argument('target', nargs='?', choices=['transport', 'cip', 'layer', 'curved', 'certification', 'all'])
    parser.add_argument('--workdir', type=Path, help='Reuse an existing runner workspace, or create a new one')
    args = parser.parse_args()
    if args.command in ('run', 'validate') and args.target is None:
        parser.error('run/validate require a target')
    if args.command not in ('run', 'validate') and args.target is not None:
        parser.error('this command does not take a target')
    if args.command == 'validate' and args.target in ('transport', 'cip'):
        parser.error('transport/CIP checks are part of smoke and their full runs')
    verify()
    if args.command == 'verify':
        return
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    work = (args.workdir or ROOT / 'runs' / f'{args.command}-{stamp}').resolve()
    reference = ROOT / 'supplementary'
    if work == ROOT or work == reference or reference in work.parents or work in ROOT.parents:
        parser.error('choose a working directory separate from repository sources')
    marker = work / '.transport-reproduction'
    if work.exists() and not marker.exists():
        parser.error('existing directory is not a runner workspace; choose a new directory')
    work.mkdir(parents=True, exist_ok=True)
    if not marker.exists():
        shutil.copytree(reference, work / 'supplementary', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        marker.write_text('Transport review reproduction workspace\n')
    supp = work / 'supplementary'
    cert = supp / 'curved_certification'
    env = os.environ.copy()
    env.update(MPLBACKEND='Agg', MPLCONFIGDIR=str(work / '.mplconfig'))
    print('Working directory:', work, flush=True)

    def execute(script, *options, cwd=None):
        cmd = [sys.executable, str(script), *map(str, options)]
        print('Running', Path(script).name, flush=True)
        subprocess.run(cmd, cwd=cwd or supp, env=env, check=True)

    def update_inputs():
        for eps in ('0.01', '1e-08'):
            for mode, levels in [('uniform', range(5)), ('adaptive', [19, 39, 59])]:
                for level in levels:
                    name = f'curved_{eps}_{mode}_{level}.npz'
                    shutil.copy2(supp / name, cert / 'inputs' / name)
        shutil.copy2(supp / 'curved_layer_results.json', cert / 'inputs/curved_layer_results.json')

    if args.command == 'smoke':
        execute(ROOT / 'tools/smoke.py', '--supplement', supp, '--output', work / 'smoke-results.json')
    elif args.command == 'figures':
        execute(supp / 'MakeFigures.py')
    elif args.command == 'run':
        targets = ['transport', 'cip', 'layer', 'curved', 'certification'] if args.target == 'all' else [args.target]
        for target in targets:
            if target == 'transport':
                execute(supp / 'transport_experiments.py', '--output', 'results.json')
            elif target == 'cip':
                execute(supp / 'cip_certification.py', '--output', 'cip_certification_results.json')
            elif target == 'layer':
                execute(supp / 'convection_diffusion.py', '--output', 'convection_diffusion_results.json')
            elif target == 'curved':
                execute(supp / 'curved_layer.py', '--output', 'curved_layer_results.json')
                update_inputs()
            elif target == 'certification':
                for name in ('run_certification.py', 'residual_minimization.py', 'adaptive_certification.py'):
                    execute(cert / name, cwd=cert)
    elif args.command == 'validate':
        targets = ['layer', 'curved', 'certification'] if args.target == 'all' else [args.target]
        for target in targets:
            if target == 'layer':
                execute(supp / 'validate_layer.py')
            elif target == 'curved':
                execute(supp / 'ValidateCurvedLayer.py', supp)
            else:
                execute(cert / 'validate_certification.py', cwd=cert)
    verify()
    print('Completed. Outputs:', work, flush=True)


if __name__ == '__main__':
    main()
