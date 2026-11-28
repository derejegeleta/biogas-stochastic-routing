import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from instance import make_instance
from model import solve, evaluate

def test_every_village_visited_once():
    inst = make_instance(n=5, K=2, n_scen=8, seed=3)
    routes, _ = solve(inst, time_limit=30)
    assert sorted(v for r in routes for v in r[1:]) == list(range(1, 6))

def test_stochastic_not_worse_in_sample():
    inst = make_instance(n=5, K=2, n_scen=8, seed=3)
    r_sto, _ = solve(inst, time_limit=30)
    r_det, _ = solve(inst, demand_scen=inst["mean_d"][None], prob=np.array([1.0]), time_limit=30)
    assert evaluate(inst, r_sto, inst["scen"])[0] <= evaluate(inst, r_det, inst["scen"])[0] + 1e-6
