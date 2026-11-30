"""H1-calibrated origin-constrained gravity, with optional destination GDP.

Run this module directly to fit both benchmarks without rerunning FERM.
GDP uses the same global log1p / population-standard-deviation transform as FERM.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
from uuid import uuid4

import numpy as np
import pandas as pd
from ferm_model import gravity_terms, fit_loglinear, metrics, rm_law

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/asia_2022'


def fit_gravity(nodes, distance, train, *, with_gdp=False):
    """Fit beta, gamma and (optionally) eta >= 0 using H1 counts only.

    p_ij proportional to population_j**beta * distance_ij**(-gamma)
    * exp(eta * x_j), excluding i=j; x_j is standardized log1p GDPpc.
    An origin-only GDP term and a common off-diagonal intercept cancel under
    row normalization, so neither is fitted. No SCI term is included.
    """
    n = len(nodes)
    counts = np.asarray(train, float)
    d = np.asarray(distance, float)
    pop = nodes.population.to_numpy(float)
    if (n < 2 or d.shape != (n, n) or counts.shape != (n, n)
            or not np.isfinite(d).all() or not np.isfinite(counts).all()
            or (counts < 0).any() or counts.sum() <= 0
            or np.any(np.diag(counts) != 0)
            or not np.isfinite(pop).all() or (pop <= 0).any()):
        raise ValueError('Require finite aligned distances, positive populations and off-diagonal counts.')
    x = np.zeros(n)
    metadata = {}
    if with_gdp:
        gdp = nodes.gdp_per_capita_2021.to_numpy(float)
        if not np.isfinite(gdp).all() or (gdp < 0).any():
            raise ValueError('GDP per capita must be finite and nonnegative.')
        logg = np.log1p(gdp)
        sd = float(logg.std(ddof=0))
        if sd <= 1e-12:
            raise ValueError('Constant GDP: its coefficient is not identifiable.')
        x = (logg-logg.mean())/sd
        metadata['gdp_transform'] = dict(column='gdp_per_capita_2021',
            transform='log1p, globally standardized over fixed country support',
            center=float(logg.mean()), scale=sd, ddof=0, reference_year=2021)
    terms = gravity_terms(nodes, pd.DataFrame(d), np.broadcast_to(x, (n, n)))
    if not with_gdp:
        terms = terms[:, :, :2]
    bounds = [(0., None)] * terms.shape[-1]
    logp, fit = fit_loglinear(terms, counts, bounds=bounds)
    p = np.exp(logp)
    if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1) or np.any(np.diag(p)):
        raise RuntimeError('Invalid fitted destination probabilities.')
    fit.update(model='origin-constrained gravity' + (' + GDP' if with_gdp else ''),
        calibration='H1 multinomial likelihood', population_exponent=fit['parameters'][0],
        distance_decay=fit['parameters'][1], parameter_bounds=bounds,
        parameter_names=['population_exponent', 'distance_decay'] + (['gdp_weight'] if with_gdp else []),
        uses_gdp=with_gdp, uses_sci=False, uses_gdp_or_sci=with_gdp,
        probability_method='analytic conditional softmax; no Monte Carlo or pseudocount', **metadata)
    if with_gdp:
        fit['gdp_weight'] = fit['parameters'][2]
    return p, fit


def save_benchmarks(run, nodes, distance, train):
    """Save both fits; refuse to overwrite existing benchmark artifacts."""
    run = Path(run)
    names = ['gravity', 'gravity_gdp']
    paths = [run/f'{name}_{suffix}' for name in names for suffix in ['fit.json', 'probabilities.csv']]
    if any(p.exists() for p in paths):
        raise FileExistsError('Benchmark outputs already exist; use a new output directory.')
    fits = [fit_gravity(nodes, distance, train, with_gdp=flag) for flag in [False, True]]
    if fits[1][1]['train_bits'] > fits[0][1]['train_bits'] + 1e-8:
        raise RuntimeError('Nested GDP model fits H1 worse than baseline; inspect optimization.')
    run.mkdir(parents=True, exist_ok=True)
    codes = nodes.iso3.tolist()
    for name, (p, fit) in zip(names, fits):
        pd.DataFrame(p, index=codes, columns=codes).to_csv(run/f'{name}_probabilities.csv')
        (run/f'{name}_fit.json').write_text(json.dumps(fit, indent=2)+'\n')
    return fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New output directory; existing directories are rejected.')
    args = parser.parse_args()
    from asia_workflow import load_archive
    nodes, distance, _, train, _ = load_archive(SOURCE)
    out = args.output or ROOT/'outputs'/('gravity_gdp_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:6])
    out.mkdir(parents=True, exist_ok=False)
    fits = save_benchmarks(out, nodes, distance, train)
    # H2 is read only after both fits have been frozen on disk.
    frame = pd.read_csv(SOURCE/'flows_test_h2.csv', index_col=0)
    codes = nodes.iso3.tolist()
    if frame.index.tolist() != codes or frame.columns.tolist() != codes:
        raise ValueError('Misaligned H2 flows.')
    test = frame.to_numpy(float)
    if not np.isfinite(test).all() or (test < 0).any() or test.sum() <= 0 or np.any(np.diag(test)):
        raise ValueError('Invalid H2 flows.')
    rm = rm_law(nodes, distance)
    rows = [dict(model='RM', train_bits=metrics(rm, train, rm)['bits'], **metrics(rm, test, rm))]
    for label, (p, fit) in zip(['Gravity', 'Gravity + GDP'], fits):
        rows.append(dict(model=label, train_bits=fit['train_bits'], **metrics(p, test, rm)))
    table = pd.DataFrame(rows)
    table.to_csv(out/'scores.csv', index=False)
    sources = [SOURCE/f for f in ['nodes.csv', 'distances_km.csv', 'flows_train_h1.csv', 'flows_test_h2.csv', 'protocol.json']]
    code = [Path(__file__), Path(__file__).with_name('ferm_model.py'), Path(__file__).with_name('asia_workflow.py')]
    (out/'provenance.json').write_text(json.dumps(dict(
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        code_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in code},
        calibration='January-June 2022', evaluation='July-December 2022',
        caveat='Exploratory comparison on previously inspected H2; GDP only, not matched GDP+SCI inputs.'), indent=2)+'\n')
    (out/'COMPLETE.json').write_text(json.dumps(dict(models=['Gravity', 'Gravity + GDP']))+'\n')
    print(table.to_string(index=False)); print('Saved:', out)


if __name__ == '__main__':
    main()
