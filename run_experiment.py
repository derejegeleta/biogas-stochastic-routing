"""Deterministic (mean-demand) vs two-stage stochastic planning.
Reports out-of-sample expected cost, VSS and an EVPI estimate.
Run:  python src/run_experiment.py"""
import numpy as np, json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from instance import make_instance
from model import solve, evaluate
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

PEN = 6.0
inst = make_instance(n=7, K=3, Q=100, n_scen=60, seed=1)
rng = np.random.default_rng(99)
test = rng.lognormal(inst["mu"], inst["sigma"], size=(2000, 7))   # fresh out-of-sample draws

r_det, _ = solve(inst, demand_scen=inst["mean_d"][None], prob=np.array([1.0]), penalty=PEN)
r_sto, _ = solve(inst, penalty=PEN)
ws = np.mean([solve(inst, demand_scen=test[s][None], prob=np.array([1.0]), penalty=PEN)[1]
              for s in range(25)])                                 # wait-and-see (perfect info)
c_det, c_sto = evaluate(inst, r_det, test, PEN), evaluate(inst, r_sto, test, PEN)
out = dict(deterministic=dict(routes=r_det, expected_cost=c_det[0], travel=c_det[1], expected_shortage=c_det[2]),
           stochastic=dict(routes=r_sto, expected_cost=c_sto[0], travel=c_sto[1], expected_shortage=c_sto[2]),
           VSS=c_det[0] - c_sto[0], wait_and_see=ws, EVPI_estimate=c_sto[0] - ws)
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/summary.json", "w"), indent=2)
print(json.dumps(out, indent=2))

fig, ax = plt.subplots(1, 2, figsize=(10, 4.5)); xy = inst["xy"]
for a, r, t in zip(ax, (r_det, r_sto), ("Deterministic (mean demand)", "Two-stage stochastic")):
    for k, route in enumerate(r):
        pts = xy[route + [0]]; a.plot(pts[:, 0], pts[:, 1], "-o", label=f"vehicle {k+1}")
    a.scatter(*xy[0], c="k", marker="s", s=90, zorder=5)
    for i in range(1, len(xy)): a.annotate(f"{i} ({inst['mean_d'][i-1]:.0f})", xy[i], fontsize=8)
    a.set_title(t); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig("results/routes.png", dpi=140)
