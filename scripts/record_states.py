"""Record per-frame filter states (host build), raw IMU and ground truth for offline analysis.
    .venv-vio/bin/python scripts/record_states.py <out_dir> "<defines>" <episode specs...>
Writes <out_dir>/<name>.npz: t, out (13), pose (24: R, p, v, g, ba, bg in the IMU-0 frame), imu (all samples),
gt (frame states), R_ci, t_ci."""
import ctypes, json, sys, os, glob
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from host_native import build, virtual_episode


def run(args):
    lib_path, spec, out_dir = args
    lib = ctypes.CDLL(str(lib_path))
    lib.init.argtypes = [ctypes.c_char_p, ctypes.c_uint32]
    lib.step.argtypes = [ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    lib.debug_pose.argtypes = [ctypes.c_void_p]
    e = virtual_episode(spec)
    config, frames = e.adapt((320, 240))
    blob = json.dumps(config).encode(); lib.init(blob, len(blob))
    n = e.num_frames
    T = np.zeros(n); O = np.zeros((n, 13)); PS = np.zeros((n, 27)); imus = []
    out = np.zeros(13); ps = np.zeros(27)
    for i, (t, frame, imu) in enumerate(e.steps(frames)):
        frame = np.ascontiguousarray(frame, dtype=np.uint8); imu = np.ascontiguousarray(imu, dtype=np.float64)
        lib.step(float(t), frame.ctypes.data, imu.ctypes.data, len(imu), out.ctypes.data)
        lib.debug_pose(ps.ctypes.data)
        T[i] = t; O[i] = out; PS[i] = ps; imus.append(np.c_[np.full(len(imu), i), imu])
    Tci = np.array(config["T_cam_imu"])
    name = spec.split("/")[-1].replace(".zip", "").replace("@", "_").replace(":", "_")
    np.savez(Path(out_dir, name + ".npz"), t=T, out=O, pose=PS, imu=np.vstack(imus), gt=e.ground_truth_state(), R_ci=Tci[:3, :3], t_ci=Tci[:3, 3])
    return name


if __name__ == "__main__":
    out_dir, defines, specs = sys.argv[1], sys.argv[2].split(), sys.argv[3:]
    os.makedirs(out_dir, exist_ok=True)
    lib = build("native/vio_ekf", defines)
    eps = []
    for e in specs:
        base, suf = (e.split("@", 1) + [""])[:2]
        for x in sorted(glob.glob(base)):
            eps.append(x + ("@" + suf if suf else ""))
    with Pool(int(os.environ.get("JOBS", 12))) as p:
        for r in p.imap_unordered(run, [(lib, s, out_dir) for s in eps]):
            print(r, flush=True)
