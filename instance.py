"""Synthetic instance generator: one biogas depot, n villages, K vehicles.
All data are SYNTHETIC and only meant to illustrate the method."""
import numpy as np

def demand_params(mean_d, cv=0.35):
    sigma = np.sqrt(np.log(1 + cv**2))
    return np.log(mean_d) - sigma**2 / 2, sigma

def make_instance(n=7, K=3, Q=100.0, n_scen=30, seed=0, cv=0.35):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 50, size=(n + 1, 2))          # node 0 = depot
    dist = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    mean_d = rng.uniform(20, 45, size=n)               # mean demand per village
    mu, sigma = demand_params(mean_d, cv)
    scen = rng.lognormal(mu, sigma, size=(n_scen, n))  # equiprobable scenarios
    return dict(xy=xy, dist=dist, mean_d=mean_d, scen=scen, K=K, Q=Q,
                prob=np.full(n_scen, 1 / n_scen), mu=mu, sigma=sigma)
