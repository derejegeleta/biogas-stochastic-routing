# Biogas Stochastic Routing: when does planning under uncertainty pay off?

A small, reproducible **two-stage stochastic mixed-integer program (MIP)** for routing vehicles from
one biogas depot to rural villages whose demand is uncertain. It compares a *deterministic* plan
(built on average demand) with a *stochastic* plan (built on demand scenarios) and quantifies the
difference with two standard measures from stochastic programming:

* **VSS** (value of the stochastic solution): how much cost the stochastic plan saves.
* **EVPI** (expected value of perfect information): how much a perfect demand forecast would be worth.

> **Data note.** All data are **synthetic**. This repo illustrates the modelling approach used in my
> biogas supply-chain research; it does not reproduce results from the field study.

## Model (see `src/model.py`)
* Stage 1: choose routes `x[i,j,k]` (vehicle `k` drives `i→j`); every village visited once; MTZ subtour elimination.
* Stage 2 (per scenario `s`): load above vehicle capacity `Q` is served by emergency delivery at a per-unit penalty.
* Objective: `travel cost + Σ_s p_s · penalty · shortage_s`. Solved with SciPy `milp` (HiGHS).

## Run
```bash
pip install -r requirements.txt
python src/run_experiment.py      # writes results/summary.json and results/routes.png
python -m pytest tests            # 2 sanity tests
```

## Result (seed 1, 7 villages, 3 vehicles, 60 training scenarios, 2,000 out-of-sample scenarios)
| Plan | Travel | Expected shortage | Expected total cost |
|---|---|---|---|
| Deterministic (mean demand) | 196.6 | 6.98 | 238.5 |
| Two-stage stochastic | 200.7 | 3.94 | **224.3** |

VSS ≈ 14.2 (about 6%); the stochastic plan travels slightly more but avoids costly shortages.
Wait-and-see cost ≈ 194.9, so EVPI ≈ 29.4: forecasting demand better is worth more than the stochastic plan itself.

## Limitations (read before citing)
* Tiny instance (7 villages); the MIP does not scale to realistic sizes without decomposition (L-shaped / Benders).
* Results depend on the seed and the penalty; the VSS can be small or even negative with few training scenarios
  (I observed this at 30 scenarios and penalty 2). Report several seeds before drawing conclusions.
* Scenario sampling error is not handled (no sample-average-approximation confidence intervals yet).

## Next steps
Rolling-horizon re-optimisation; Benders decomposition; distributionally robust variant (Wasserstein ball) replacing the scenario average.
