"""Offline check of a long-window inertial scale fit on recorded filter states (scripts/record_states.py).
For each window of W seconds ending at frame i (every `hop` frames): keyframes every `kf` frames,
    s * (p_k - p_0) = v0 tau_k + (g + dg) tau_k^2 / 2 + D_k     (world = IMU-0, D from R_hat (a - ba_hat))
solved by least squares for s, v0 (and dg perpendicular to g when GFIT=1). Compares the implied velocity at the window end
with the filter's velocity and the truth."""
import sys, glob, os
import numpy as np


def expso3(w):
    th = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-9: return np.eye(3) + K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th**2 * K @ K


def qm(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def analyze(path, W=3.0, hop=10, kf=4, gfit=False, ridge=0.0):
    d = np.load(path)
    t, pose, imu, gt, R_ci = d["t"], d["pose"], d["imu"], d["gt"], d["R_ci"]
    n = len(t); R_ic = R_ci.T
    R = pose[:, :9].reshape(n, 3, 3); p = pose[:, 9:12]; v = pose[:, 12:15]; g = pose[:, 15:18]; ba = pose[:, 18:21]; bg = pose[:, 21:24]
    # per-frame world specific-force velocity increment, as the filter's propagation computes it
    Rf = np.zeros((n, 3)); Tf = np.zeros(n)
    fi = imu[:, 0].astype(int); ts = imu[:, 1]
    tl = ts[0]
    for i in range(1, n):
        m = fi == i
        r = imu[m]
        dts = np.diff(np.r_[tl, r[:, 1]]); tl = r[-1, 1] if len(r) else tl
        ok = (dts > 0) & (dts < 0.1)
        if not ok.any(): continue
        T_ = dts[ok].sum(); fs = (r[ok, 2:5] * dts[ok, None]).sum(0) - ba[i-1] * T_; ws = (r[ok, 5:8] * dts[ok, None]).sum(0) - bg[i-1] * T_
        Rf[i] = R[i-1] @ expso3(ws * 0.5) @ fs; Tf[i] = T_
    # cumulative V and D (world), relative to frame 0
    V = np.zeros((n, 3)); D = np.zeros((n, 3)); tc = np.zeros(n)
    for i in range(1, n):
        D[i] = D[i-1] + V[i-1] * Tf[i] + 0.5 * Rf[i] * Tf[i]
        V[i] = V[i-1] + Rf[i]; tc[i] = tc[i-1] + Tf[i]
    # truth in the IMU-0 frame (camera centre; lever arm ignored)
    Rg = np.array([qm(q) for q in gt[:, 3:7]])
    vt = np.einsum("ij,njk,nk->ni", R_ic, Rg, gt[:, 7:10])
    pt = gt[:, :3] @ R_ic.T
    if os.environ.get("ORACLE_P"): p = pt.copy()
    if os.environ.get("ORACLE_RG"):   # true rotation, gravity fitted from truth (a_m = R^T (acc - g)), ba = 0
        Rw = np.einsum("ij,njk,kl->nil", R_ic, Rg, R_ci)
        acc = np.gradient(vt, t, axis=0)
        fi_ = np.clip(np.searchsorted(t, imu[:, 1]), 0, n - 1)
        rhs_ = acc[fi_] - np.einsum("nij,nj->ni", Rw[fi_], imu[:, 2:5])
        gt_g = np.median(rhs_[len(rhs_)//10:], axis=0)
        R = Rw; g = np.tile(gt_g, (n, 1)); ba = np.zeros((n, 3))
        if os.environ.get("DBG"): print("true g", gt_g, np.linalg.norm(gt_g), "filter g end", pose[-1, 15:18])
        tl = ts[0]; Rf[:] = 0
        for i in range(1, n):
            r = imu[fi == i]
            dts = np.diff(np.r_[tl, r[:, 1]]); tl = r[-1, 1] if len(r) else tl
            ok = (dts > 0) & (dts < 0.1)
            if ok.any(): Rf[i] = (np.einsum("nij,nj->ni", Rw[np.full(ok.sum(), i)], r[ok, 2:5]) * dts[ok, None]).sum(0)
        V[:] = 0; D[:] = 0
        for i in range(1, n):
            D[i] = D[i-1] + V[i-1] * Tf[i] + 0.5 * Rf[i] * Tf[i]; V[i] = V[i-1] + Rf[i]
    fps = 1 / np.median(np.diff(t)); w = int(round(W * fps))
    res = []
    for i in range(w, n, hop):
        i0 = i - w
        ks = np.arange(i0, i + 1, kf)
        if ks[-1] != i: ks = np.r_[ks, i]
        tau = tc[ks] - tc[i0]
        dp = p[ks] - p[i0]
        Dk = D[ks] - D[i0] - V[i0] * tau[:, None]
        gk = g[i]
        rows, rhs = [], []
        gh = gk / np.linalg.norm(gk); e1 = np.cross(gh, [1, 0, 0]); e1 = e1 if np.linalg.norm(e1) > 0.1 else np.cross(gh, [0, 1, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(gh, e1)
        for k in range(1, len(ks)):
            for a in range(3):
                row = [dp[k, a]] + [-tau[k] * (a == b) for b in range(3)]
                if gfit: row += [-0.5 * tau[k]**2 * e1[a], -0.5 * tau[k]**2 * e2[a]]
                rows.append(row); rhs.append(0.5 * gk[a] * tau[k]**2 + Dk[k, a])
        A = np.array(rows); b = np.array(rhs)
        if ridge > 0:   # weak prior: s ~ 1
            A = np.vstack([A, np.r_[ridge, np.zeros(A.shape[1] - 1)]]); b = np.r_[b, ridge * 1.0]
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        s, v0 = x[0], x[1:4]
        dg = x[4] * e1 + x[5] * e2 if gfit else 0
        T = tau[-1]
        v_end = v0 + (gk + dg) * T + (V[i] - V[i0])          # velocity at frame i, metric
        # true scale of the filter's displacement over the window
        dpt = pt[ks] - pt[i0]
        s_true = (dp * dpt).sum() / max((dp * dp).sum(), 1e-12)
        res.append((i, s, s_true, np.linalg.norm(v_end - vt[i]), np.linalg.norm(v[i] - vt[i]), np.linalg.norm(vt[i]),
                    np.linalg.norm(dp[-1]), np.linalg.norm(dpt[-1]), np.linalg.norm(v_end / max(s, 1e-3) - vt[i]) if False else 0))
    return np.array(res)


if __name__ == "__main__":
    W = float(os.environ.get("W", 3)); gfit = os.environ.get("GFIT", "0") == "1"; ridge = float(os.environ.get("RIDGE", 0))
    groups = {}
    for f in sorted(glob.glob(sys.argv[1] + "/*.npz")):
        name = os.path.basename(f)
        grp = "x3" if "_3.npz" in name else ("s3t" if "Train-3-" in name else ("agc" if name.startswith("sim-") else "s3"))
        r = analyze(f, W=W, gfit=gfit, ridge=ridge)
        groups.setdefault(grp, []).append(r)
        if os.environ.get("V"):
            print(f"{name[:44]:44s} s med {np.median(r[:,1]):5.2f} s_true med {np.median(r[:,2]):5.2f} | v err fit {np.sqrt(np.mean(r[:,3]**2)):5.2f} filt {np.sqrt(np.mean(r[:,4]**2)):5.2f} |v| {np.sqrt(np.mean(r[:,5]**2)):5.2f}")
    for g_, rs in groups.items():
        r = np.vstack(rs)
        print(f"{g_:10s} n={len(rs):2d} windows {len(r):5d}: v RMSE fit {np.sqrt(np.mean(r[:,3]**2)):5.2f}  filter {np.sqrt(np.mean(r[:,4]**2)):5.2f}  "
              f"median fit {np.median(r[:,3]):5.2f} filter {np.median(r[:,4]):5.2f}  |v_true| rms {np.sqrt(np.mean(r[:,5]**2)):4.2f}  "
              f"s med {np.median(r[:,1]):5.2f} s_true med {np.median(r[:,2]):5.2f} corr {np.corrcoef(np.clip(r[:,1],-5,5), np.clip(r[:,2],-5,5))[0,1]:5.2f}")
