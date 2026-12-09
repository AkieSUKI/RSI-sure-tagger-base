"""Fit this round's joint READ/SONAR reward policy on the three disjoint Dev splits."""
import argparse
import json
import os
import tempfile
import time
from pathlib import Path

from round_evidence import DEFAULT_RUN, HERE, ROOT, SPLITS, binding, digest, joined, read_json, router_view, iter_rows, round_input
from reward_router import active, atomic, fit_router, indexed_map, marginal_labels, norm
from formal_router_resume import locked


def loo_labels(run, iteration, workers):
    """A leave-one-expert-out target uses the baseline fusion, before any reward model fit."""
    folder = run / 'work' / f'r{iteration}_loo'
    src = round_input(run, iteration) / 'router_train.jsonl'
    sig = dict(round=iteration, train_sha256=digest(src), router_sha256=digest(HERE.parent / 'reward_router.py'),
               fusion_sha256=digest(ROOT / 'pipeline/rsi_fusion.py'))
    marker, path = folder / 'receipt.json', folder / 'marginals.jsonl'
    with locked(folder, 'labels'):
        if marker.exists():
            old = read_json(marker)
            if old['binding'] != sig or digest(path) != old['output_sha256']:
                raise ValueError(f'changed cached LOO labels: {marker}')
            return path
        rows = [{k: r[k] for k in ('sample_id', 'reference', 'texts', 'base_weights')}
                for r in iter_rows(src)]
        if len(rows) != SPLITS['router_train'] or len({r['sample_id'] for r in rows}) != len(rows):
            raise ValueError('expected exact registered router_train coverage')

        def one(i):
            row = rows[i]
            texts = active(row)
            base = norm({e: float(row['base_weights'][e]) for e in texts})
            return dict(sample_id=row['sample_id'], labels=marginal_labels(row, (texts, base, None, None)))

        with tempfile.TemporaryDirectory(dir=folder) as temp:
            tmp = Path(temp) / path.name
            with tmp.open('x') as out:
                for result in indexed_map(one, len(rows), workers):
                    out.write(json.dumps(result, allow_nan=False) + '\n')
            tmp.replace(path)
            atomic(marker, dict(binding=sig, rows=len(rows), output_sha256=digest(path)))
    return path


def fit(run, iteration, workers):
    import numpy as np

    start = time.monotonic()
    dest = run / f'round{iteration}' / 'router'
    inputs = binding(run, iteration, SPLITS)
    code = (Path(__file__), HERE / 'round_evidence.py', HERE.parent / 'reward_router.py',
            ROOT / 'pipeline/rsi_fusion.py')
    settings = dict(round=iteration, inputs=inputs, code={p.name: digest(p) for p in code},
                    advanced=False, required_mode='sonar_read', seed=20261202, k=12)
    label_file = loo_labels(run, iteration, workers)
    with locked(dest.parent, 'fit_router'):
        marker = dest / 'fit_receipt.json'
        if marker.exists():
            receipt = read_json(marker)
            if receipt['binding'] != settings or any(
                    digest(dest / f) != value for f, value in receipt['outputs'].items()):
                raise ValueError(f'changed completed router: {marker}')
            print(f'Verified completed router: {dest}', flush=True)
            return
        data = {name: [router_view(r, True) for r in joined(run, iteration, name)] for name in SPLITS}
        if {n: len(v) for n, v in data.items()} != SPLITS:
            raise ValueError('incomplete Dev calibration splits')
        if len({r['dataset'] for rows in data.values() for r in rows}) != 8:
            raise ValueError('router fitting must cover eight domains excluding Earnings22')
        ref = data['reference']
        bounds = {}
        for name, vals in [('read_mean_nll', [s['mean_nll'] for r in ref for s in r['read'].values()]),
                           ('sonar_cosine', [s for r in ref for s in r['sonar'].values()])]:
            bounds[name] = np.quantile(vals, [0.05, 0.95]).tolist()
        print(f'Verified {sum(SPLITS.values())} rows. Fitting {settings["required_mode"]} with {workers} CPU workers.', flush=True)
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix='.fit-') as temp:
            stage = Path(temp) / 'router'
            labels = {r['sample_id']: r['labels'] for r in iter_rows(label_file)}
            artifact = fit_router(*data.values(), stage, k=settings['k'], seed=settings['seed'],
                                  required_mode=settings['required_mode'], workers=workers,
                                  advanced=False, oracle_diagnostics=False, cached_marginals=labels)
            artifact['quality_bounds'] = bounds
            artifact['round'] = iteration
            atomic(stage / 'router.json', artifact)
            outputs = {f.name: digest(f) for f in stage.iterdir() if f.is_file()}
            atomic(stage / marker.name, dict(binding=settings, outputs=outputs, counts=SPLITS,
                                             workers=workers, elapsed_sec=time.monotonic() - start,
                                             router_sha256=outputs['router.json']))
            os.rename(stage, dest)
        print(f'Published router and fit receipt: {dest}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--round', type=int, choices=(1, 2), required=True)
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--prepare-labels', action='store_true', help='Precompute LOO targets while SONAR is running.')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    if args.prepare_labels:
        print(loo_labels(args.run_dir.resolve(), args.round, args.workers), flush=True)
    else:
        fit(args.run_dir.resolve(), args.round, args.workers)
