"""Stage-3-like flights without useful images, fast: the same simulator, autopilot and IMU as
scripts/make_stage3_episodes.py, but rendered at a tiny resolution with a huge frame stride, and every stored frame black.
Only for IMU-only estimators (native/imu_heading) and trajectory statistics. Run through scripts/sim_imu_only.sh
(applies the agile autopilot patch while it runs).

    python scripts/sim_imu_only.py -o work/data/imu3 --scene ProcTHOR-Train-7 --episodes 4 --seed 5000 --duration 60
"""
import argparse
import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from viobench.tools.datasets.generate import simulation as simmod  # noqa: E402
from viobench.tools.datasets.generate.simulation import SimConfig, scene_references, simulate  # noqa: E402
from viobench.tools.datasets.storage import write_episode  # noqa: E402
from make_stage3_episodes import crop  # noqa: E402


@dataclass(frozen=True)
class FastSim(SimConfig):
    render_w: int = 16
    render_h: int = 12

    def render_header(self, imu_rate_hz):
        text = simmod.TEMPLATE.read_text()
        values = {"INSTANCES": self.instances, "WIDTH": self.render_w, "HEIGHT": self.render_h,
                  "FOV_RANGE": repr(float(self.fov_range)), "HOLD_STEPS": int(round(self.hold_seconds * imu_rate_hz)),
                  "WAYPOINTS": self.num_waypoints}
        for key, value in values.items():
            text = text.replace(f"@{key}@", str(value))
        text = text.replace("static constexpr TI FRAME_STRIDE = 1;", "static constexpr TI FRAME_STRIDE = 1000000;")
        cache = Path(os.environ.get(simmod.CACHE_VARIABLE, Path.home() / ".cache" / "viobench"))
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / f"hyperdrone_world-{hashlib.sha256(text.encode()).hexdigest()[:12]}.h"
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
        return path


BLACK = np.zeros((480, 640, 3), np.uint8)


def black_camera(rng, imu_rate_hz):
    exposure = float(rng.uniform(0.0, 0.05))
    return 1, (lambda renders, _rng: BLACK), {"exposure_drawn_seconds": exposure}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--scene", nargs="+", default=["ProcTHOR-Train-1"])
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--seed", type=int, default=5000)
    p.add_argument("--duration", type=float, default=60.0)
    p.add_argument("--crop", type=float, default=5.0)
    p.add_argument("--fov", type=float, default=105.0)
    p.add_argument("--fov-range", type=float, default=30.0)
    p.add_argument("--spool", default=None)
    a = p.parse_args(argv)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    sim = FastSim(instances=min(4, a.episodes), duration_seconds=a.duration + a.crop, waypoints=0, fov_range=a.fov_range,
                  hold_seconds=0.0, spool=a.spool, fov=a.fov)
    for episode in simulate(sim, scene_references(a.scene), a.episodes, seed=a.seed, camera=black_camera, name="i3"):
        episode = crop(episode, a.crop)
        path = write_episode(episode, out / f"{episode.name}-{a.seed}.zip")
        gt = episode.ground_truth
        dist = float(np.linalg.norm(np.diff(gt[:, 1:4], axis=0), axis=1).sum())
        dur = gt[-1, 0] - gt[0, 0]
        print(f"wrote {path}: {episode.num_frames} frames, path {dist:.1f} m in {dur:.1f} s ({dist / max(dur, 1e-9):.2f} m/s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
