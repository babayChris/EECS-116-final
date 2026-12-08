"""Rotor-drag check: does the accelerometer residual (measured minus kinematic specific force from ground truth) track
body velocity? Negative on the synthetic episodes (R^2 ~ 0). Usage: .venv-vio/bin/python scripts/drag_check.py <episode.zip> ..."""
import sys, numpy as np
from viobench.tools.datasets.sources import episodes
def quat_R(q):
    x, y, z, w = q.T
    return np.stack([np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], -1), np.stack([2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], -1),
                     np.stack([2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1)], -2)
allv, allr, allf = [], [], []
for path in sys.argv[1:]:
    e = next(episodes(path))
    gt = e.ground_truth; t = gt[:, 0]; pos = gt[:, 1:4]; R = quat_R(gt[:, 4:8])
    vel = np.gradient(pos, t, axis=0); acc = np.gradient(vel, t, axis=0)
    imu = e.imu; ti = imu[:, 0]
    # smooth to 20 Hz-ish windows to beat noise
    def interp(a): return np.stack([np.interp(ti, t, a[:, j]) for j in range(3)], 1)
    vi, ai = interp(vel), interp(acc)
    idx = np.clip(np.searchsorted(t, ti), 0, len(t) - 1); Ri = R[idx]
    g = np.array([0, 0, -9.81])
    vb = np.einsum('nji,nj->ni', Ri, vi)               # body velocity R^T v
    fk = np.einsum('nji,nj->ni', Ri, ai - g)           # kinematic specific force
    f = imu[:, 1:4]
    k = 40  # average 0.2 s blocks
    n = len(ti) // k * k
    blk = lambda a: a[:n].reshape(-1, k, 3).mean(1)
    allv.append(blk(vb)); allr.append(blk(f - fk)); allf.append(blk(f))
    vb_, r_ = blk(vb), blk(f - fk)
    print(path.split('/')[-1][:40], "speed %.2f  |f-fk| xy %.3f  z %.3f" % (np.linalg.norm(vb_, axis=1).mean(), np.abs(r_[:, :2]).mean(), np.abs(r_[:, 2]).mean()),
          " corr(rx,vx) %.2f corr(ry,vy) %.2f" % (np.corrcoef(r_[:, 0], vb_[:, 0])[0, 1], np.corrcoef(r_[:, 1], vb_[:, 1])[0, 1]))
v = np.concatenate(allv); r = np.concatenate(allr)
for j, nme in enumerate("xyz"):
    kfit = np.dot(v[:, j], r[:, j]) / np.dot(v[:, j], v[:, j])
    res = r[:, j] - kfit * v[:, j]
    print(f"axis {nme}: r = {kfit:.3f} * v   R2 {1 - res.var() / r[:, j].var():.2f}  std r {r[:, j].std():.3f}  std v {v[:, j].std():.3f}")
