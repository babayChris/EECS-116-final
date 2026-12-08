"""Ground-truth motion statistics per episode: speed, RMS acceleration, and the displacement that acceleration causes over
2 s windows (the signal a long-window inertial scale fit sees). Usage: .venv-vio/bin/python scripts/accel_stats.py <episode.zip> ..."""
import sys, numpy as np
from viobench.tools.datasets.sources import episodes
for path in sys.argv[1:]:
    e = next(episodes(path))
    gt = e.ground_truth; t = gt[:, 0]; pos = gt[:, 1:4]
    # smooth position to ~0.2 s, then differentiate
    k = 9; ker = np.ones(k) / k
    ps = np.stack([np.convolve(pos[:, j], ker, 'same') for j in range(3)], 1)[k:-k]; ts = t[k:-k]
    v = np.gradient(ps, ts, axis=0); a = np.gradient(v, ts, axis=0)
    an = np.linalg.norm(a, axis=1); vn = np.linalg.norm(v, axis=1)
    # displacement predicted by IMU over 2 s windows vs constant-velocity: how much acceleration "signal" per window
    dt = np.median(np.diff(ts)); w = int(2.0 / dt)
    sig = [np.linalg.norm(ps[i + w] - ps[i] - v[i] * (ts[i + w] - ts[i])) for i in range(0, len(ps) - w, w // 2)]
    print(f"{path.split('/')[-1][:38]:38s} dur {t[-1]-t[0]:5.1f}s speed {vn.mean():.2f} m/s (max {vn.max():.2f})  |a| rms {np.sqrt((an**2).mean()):.2f} m/s2  2s accel-displacement median {np.median(sig):.2f} m")
