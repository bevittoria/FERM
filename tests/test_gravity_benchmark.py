"""Regression and scientific invariants for the GDP gravity extension."""
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from ferm_model import gravity_terms, normalize_logits
from gravity_benchmark import fit_gravity, save_benchmarks, SOURCE
from asia_workflow import load_archive


class GravityGDPTests(unittest.TestCase):
    def test_archived_baseline_and_nested_training_likelihood(self):
        nodes, distance, _, train, _ = load_archive(SOURCE)
        p0, f0 = fit_gravity(nodes, distance, train)
        p1, f1 = fit_gravity(nodes, distance, train, with_gdp=True)
        np.testing.assert_allclose(f0['parameters'], [.34852190067968547, .5965587890716231], atol=1e-7)
        self.assertAlmostEqual(f0['train_bits'], 5.01039579208915, places=8)
        self.assertLessEqual(f1['train_bits'], f0['train_bits']+1e-9)
        for p in [p0, p1]:
            np.testing.assert_allclose(p.sum(1), 1)
            np.testing.assert_array_equal(np.diag(p), 0)
            totals=np.arange(1,len(p)+1)*100
            np.testing.assert_allclose((totals[:, None]*p).sum(1), totals)

    def test_recover_planted_gdp_effect_and_origin_cancellation(self):
        rng = np.random.default_rng(415)
        n = 10
        nodes = pd.DataFrame(dict(iso3=[str(i) for i in range(n)],
            population=np.exp(rng.normal(9, 1, n)),
            gdp_per_capita_2021=np.exp(rng.normal(8, 1, n))))
        xy = rng.uniform(size=(n,2))
        distance = np.linalg.norm(xy[:,None]-xy[None,:],axis=2)
        v = np.log1p(nodes.gdp_per_capita_2021.to_numpy())
        x = (v-v.mean())/v.std(ddof=0)
        terms = gravity_terms(nodes, pd.DataFrame(distance), np.broadcast_to(x,(n,n)))
        beta = np.array([.6, .8, .45])
        truth = np.exp(normalize_logits(terms@beta))
        # Exact expected counts isolate optimization from random observation noise.
        pred, fit = fit_gravity(nodes, distance, 10000*truth, with_gdp=True)
        np.testing.assert_allclose(fit['parameters'], beta, atol=2e-6)
        np.testing.assert_allclose(pred, truth, atol=1e-7)
        np.testing.assert_allclose(np.exp(normalize_logits(terms@beta-x[:,None]*beta[2])),truth, atol=1e-14)
        plain = np.exp(normalize_logits(terms[:,:,:2]@beta[:2]))
        np.testing.assert_allclose(np.exp(normalize_logits(terms@np.r_[beta[:2],0.])),plain)

    def test_no_overwrite_and_invalid_gdp(self):
        nodes,distance,_,train,_=load_archive(SOURCE)
        with tempfile.TemporaryDirectory() as directory:
            save_benchmarks(directory,nodes,distance,train)
            before=(Path(directory)/'gravity_fit.json').read_bytes()
            with self.assertRaises(FileExistsError):
                save_benchmarks(directory,nodes,distance,train)
            self.assertEqual(before,(Path(directory)/'gravity_fit.json').read_bytes())
        for bad in [np.nan,-1.,100.]:
            altered=nodes.copy();altered['gdp_per_capita_2021']=bad
            with self.assertRaises(ValueError):
                fit_gravity(altered,distance,train,with_gdp=True)


if __name__ == '__main__':
    unittest.main()
