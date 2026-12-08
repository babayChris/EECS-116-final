"""Offline IMU-only "heading x speed" estimator (no vision): position advances along the camera's horizontal forward
direction (gyro-integrated) at a modelled speed. Prints unaligned ATE per set against zero output, plus diagnostics
(angle between true horizontal velocity and camera forward, true speed statistics).

    .venv-vio/bin/python scripts/imu_heading.py "s3:work/data/s3/*.zip" "agc:work/data/agile_crop/*.zip"
Env: V0 (m/s, default 0.8), TURN (rad/s, speed -> 0 at this yaw rate; 0 = off), ORACLE=speed|bias|dir (comma list),
     GUP_TAU (s, running gravity average; default inf = mean since start)
"""
import glob, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def expm(w):
    th = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th**2 * K @ K


def qm(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def run(spec):
    from host_native import virtual_episode
    from viobench.tools.runner.metrics import evaluate_trajectory
    V0 = float(os.environ.get("V0", "0.8")); TURN = float(os.environ.get("TURN", "0"))
    orc = set(filter(None, os.environ.get("ORACLE", "").split(",")))
    e = virtual_episode(spec)
    config, _ = e.adapt((320, 240))
    T = np.array(config["T_cam_imu"]); Rci = T[:3, :3]
    gt = e.ground_truth_state(); ft = e.frame_times; n = len(ft)
    Rgt_c = np.array([qm(q) for q in gt[:, 3:7]])          # camera k -> camera 0
    Rgt_w = np.einsum("ij,njk,kl->nil", Rci.T, Rgt_c, Rci)  # imu k -> imu 0
    pc = gt[:, 0:3]                                          # camera position in camera-0 axes
    vw_true = np.gradient(pc, ft, axis=0) @ Rci              # rows: (Rci^T v)^T, world = imu-0 axes
    imu = e.imu.copy()
    if "bias" in orc:
        def logso3(M):
            th = np.arccos(np.clip((np.trace(M) - 1) / 2, -1, 1)); w = np.array([M[2,1]-M[1,2], M[0,2]-M[2,0], M[1,0]-M[0,1]])
            return w * (0.5 if th < 1e-8 else th / (2 * np.sin(th)))
        dif = []
        for i in range(n - 1):
            m = (imu[:, 0] > ft[i]) & (imu[:, 0] <= ft[i + 1])
            if m.any(): dif.append(imu[m, 4:7].mean(0) - logso3(Rgt_w[i].T @ Rgt_w[i + 1]) / (ft[i + 1] - ft[i]))
        imu[:, 4:7] -= np.median(dif, 0)
    R = np.eye(3); p = np.zeros(3); up_sum = np.zeros(3); est = np.zeros((n, 13)); est[:, 6] = 1
    fwd_c = Rci.T @ np.array([0, 0, 1.0])
    ang = []; t_prev = ft[0]; j = 0; fh_prev = fwd_c
    yaw_rate = 0.0
    LEAK = float(os.environ.get("LEAK", "0")); VMAX = float(os.environ.get("VMAX", "2.0")); GT = float(os.environ.get("GUP_TAU", "0"))
    s_obs = V0; up_ema = None; a_f = 0.0
    VZT = float(os.environ.get("VZ", "0")); ZT = float(os.environ.get("ZLEAK", "0")); vz = 0.0; z_up = 0.0; nsum = 0
    KP = float(os.environ.get("MAHONY", "0")); KI = float(os.environ.get("MKI", "0")); bhat = np.zeros(3)
    for i in range(n):
        t = ft[i]
        while j < len(imu) and imu[j, 0] <= t + 1e-9:
            dt = imu[j, 0] - t_prev if j > 0 else 0.0
            if dt > 0:
                wc = imu[j, 4:7] - bhat
                if KP > 0 and np.linalg.norm(up_sum) > 0:
                    ub = R.T @ (up_sum / np.linalg.norm(up_sum)); fb = imu[j, 1:4] / np.linalg.norm(imu[j, 1:4])
                    e = np.cross(fb, ub)        # rotate the body so that the predicted up moves toward the measured one
                    wc = wc - KP * e; bhat += KI * e * dt
                R = R @ expm(wc * dt)
            fw = (Rgt_w[np.searchsorted(ft, imu[j, 0]).clip(0, n - 1)] if "rot" in orc else R) @ imu[j, 1:4]
            up_sum += fw; nsum += 1
            if VZT > 0 and dt > 0 and nsum > 200:
                un_ = up_sum / np.linalg.norm(up_sum); gmag = np.linalg.norm(up_sum) / nsum
                vz += (fw @ un_ - gmag) * dt - vz * dt / VZT
            if dt > 0 and GT > 0:
                up_ema = fw.copy() if up_ema is None else up_ema + (fw - up_ema) * min(1.0, dt / GT)
            if dt > 0 and LEAK > 0 and i > 0:
                uu = (up_ema if GT > 0 else up_sum) / np.linalg.norm(up_ema if GT > 0 else up_sum)
                a_f = (fw - 9.81 * uu) @ fh_prev
                s_obs = min(VMAX, max(0.0, s_obs + a_f * dt - (s_obs - V0) * dt / LEAK))
            t_prev = imu[j, 0]; j += 1
        if "rot" in orc:
            R = Rgt_w[i]
        u = up_sum / (np.linalg.norm(up_sum) + 1e-12)
        if GT > 0 and up_ema is not None:
            u = up_ema / np.linalg.norm(up_ema)
        f = R @ fwd_c; fh = f - (f @ u) * u; fh /= np.linalg.norm(fh) + 1e-12
        LEAD = float(os.environ.get("LEAD", "0"))
        if LEAD:
            wb_ = imu[max(j - 1, 0), 4:7] - bhat
            yr_s = (R @ wb_) @ u
            lead_s = locals().get("lead_s", 0.0) + float(os.environ.get("LEAD_A", "0.2")) * (yr_s - locals().get("lead_s", 0.0))
            al = float(np.clip(LEAD * lead_s, -float(os.environ.get("LEADMAX", "0.8")), float(os.environ.get("LEADMAX", "0.8"))))
            fh = np.cos(al) * fh + np.sin(al) * np.cross(u, fh)
        w_body = imu[max(j - 1, 0), 4:7]
        yaw_rate = 0.8 * yaw_rate + 0.2 * abs((R @ w_body) @ u)
        vh = vw_true[i] - (vw_true[i] @ u) * u
        sp_true = np.linalg.norm(vh)
        if sp_true > 0.2:
            ang.append(np.degrees(np.arccos(np.clip(vh @ fh / sp_true, -1, 1))))
        fh_prev = fh
        DEC = float(os.environ.get("DECAY", "0"))
        s = sp_true if "speed" in orc else (s_obs if LEAK > 0 else V0) * (1.0 / (1 + (t - ft[0]) / DEC) if DEC > 0 else 1.0) * (max(0.0, 1 - yaw_rate / TURN) if TURN > 0 else 1.0)
        v = vh if "dir" in orc and "speed" in orc else s * (vh / (sp_true + 1e-9) if "dir" in orc else fh)
        if i > 0:
            p = p + v * (t - ft[i - 1])
            if VZT > 0:
                z_up += vz * (t - ft[i - 1]) - (z_up * (t - ft[i - 1]) / ZT if ZT > 0 else 0)
        p_out = p + (z_up * u if VZT > 0 else 0)
        est[i, 0:3] = Rci @ (p_out if i > 0 else p)
    m = evaluate_trajectory(gt, est, ft)
    z = np.zeros((n, 13)); z[:, 6] = 1
    m0 = evaluate_trajectory(gt, z, ft)
    sp = np.linalg.norm(vw_true, axis=1)
    return spec, m.ate_rmse, m0.ate_rmse, np.median(ang) if ang else np.nan, np.mean(np.array(ang) < 30) if ang else np.nan, sp.mean(), np.percentile(sp, 90)


def main():
    sets = []
    for a in sys.argv[1:]:
        name, pat = a.split(":", 1)
        eps = []
        for x in pat.split(","):
            if "@" in x:
                b, s = x.split("@", 1); eps += [f"{g}@{s}" for g in sorted(glob.glob(b))]
            else:
                eps += sorted(glob.glob(x))
        sets.append((name, eps))
    allep = [e for _, es in sets for e in es]
    with Pool(int(os.environ.get("JOBS", "8"))) as pool:
        res = dict((r[0], r) for r in pool.map(run, allep))
    tot = [0, 0]
    for name, es in sets:
        r = np.array([res[e][1:] for e in es])
        print(f"{name:6s} n={len(es):2d} ATE {r[:,0].mean():6.3f}  zero {r[:,1].mean():6.3f}  ratio {r[:,0].mean()/r[:,1].mean():5.2f}  "
              f"dir-err med {np.nanmedian(r[:,2]):5.1f} deg  <30deg {np.nanmean(r[:,3]):4.2f}  speed mean {r[:,4].mean():4.2f} p90 {r[:,5].mean():4.2f}")
        if os.environ.get("V"):
            for e in es: print("   ", Path(e.split("@")[0]).name[:40], " ".join(f"{x:6.2f}" for x in res[e][1:]))


if __name__ == "__main__":
    main()
