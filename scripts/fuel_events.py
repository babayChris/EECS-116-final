"""Per-frame sandbox fuel against per-frame work counts from a P_EVENTS=1 build: least-squares unit costs and the
work done on the most expensive frames.
    .venv-vio/bin/python scripts/fuel_events.py <events.wasm> <episode.zip> [...]"""
import sys, tempfile
import numpy as np
from viobench.tools.datasets.sources import episodes
from viobench.tools.runner.run import run_episode
from viobench.tools.runner.engine import Engine
eng = Engine()
names = ["track", "retry", "refresh", "cells", "newfeat", "vprior", "cov", "ekf_m", "cand", "clone"]
X, Y, tags = [], [], []
for path in sys.argv[2:]:
    ep = next(episodes(path))
    _, est, fuel = run_episode(sys.argv[1], ep, eng, None, tempfile.mkdtemp())
    est = np.asarray(est); fuel = np.asarray(fuel, float)
    for i in range(len(fuel)):
        a, b, c = (int(round(x)) for x in est[i, 10:13])
        e = [a % 100, a // 100 % 100, a // 10000, b % 100, b // 100 % 100, b // 10000 % 100, b // 1000000, c % 1000, c // 1000 % 1000, c // 1000000]
        X.append(e); Y.append(fuel[i]); tags.append((path.split("/")[-1][3:28], i))
X = np.array(X, float); Y = np.array(Y)
A = np.c_[X, np.ones(len(X))]
coef, *_ = np.linalg.lstsq(A[10:], Y[10:], rcond=None)
res = Y - A @ coef
print("unit costs (k):", {n: round(c / 1e3, 2) for n, c in zip(names + ["fixed"], coef)}, " residual std %.1fk" % (res[10:].std() / 1e3))
print("max %.0fk  p99 %.0fk  median %.0fk" % (Y.max() / 1e3, np.percentile(Y, 99) / 1e3, np.median(Y) / 1e3))
for i in np.argsort(-Y)[:15]:
    print(f"{tags[i][0]} frame {tags[i][1]:4d} fuel {Y[i]/1e3:5.0f}k pred {(A[i]@coef)/1e3:5.0f}k  " + " ".join(f"{n}={int(x)}" for n, x in zip(names, X[i]) if x))
