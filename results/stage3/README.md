# Stage 3 preparation (November 26 - December 6, 2026)

Work on branch `victor/stage3`. Numbers are local (WASM sandbox unless noted) except the server section below.

## What changed for stage 3

The TA announcement: same trajectory distribution as stage 2 (agile flights that start in motion, unaligned ATE),
horizontal FoV uniform in 75–135° per episode, motion blur with exposure uniform in 0–50 ms, 12 of 24 episodes in rooms,
6 in a large empty warehouse, 6 in a forest. More (real-world) episodes may be added.

Our stage 2 estimator (`native/klt_bounded`, `r4_clamp`) cannot meet that: it assumes a start at rest for gravity, so on
in-flight starts its rotation error is 68–108° (cropped public flights, below), and its step length is a guessed speed.

## New estimator: `native/vio_ekf`

A compact MSCKF-style visual-inertial filter in C++ without OpenCV (about 1,500 lines, `solution.cpp` + `params.h`):

- State: attitude, position, velocity, gyro and accelerometer bias, **gravity vector** (world = IMU frame at frame 0, so
  in-flight starts need no level or rest assumption and the output needs no alignment), 3–4 cloned poses, optional
  SLAM points (world xyz).
- Front end: patches read straight from the RGB **green channel** (no gray image), integer-grid templates, IMU-predicted
  translation-only LK, Shi-Tomasi corners searched one or two grid cells per frame.
- Updates: features seen in >= 3 clones are triangulated (anchored inverse depth), projected onto the left null space of
  the point Jacobian (Mourikis & Roumeliotis 2007), chi-square gated, QR-compressed over the clone columns and applied in
  one EKF update. Low-parallax points keep an inverse-depth prior; a weak zero-mean velocity pseudo-measurement bounds
  IMU-only drift on blank walls; a watchdog restarts the filter from the last good pose on a non-finite state.
- Fuel: the update's rows are built on one frame and applied on the next (worst frame roughly halved), the corner search
  and velocity prior run on the frames without an update, f64x2/f32x4 SIMD kernels, sparse transition matrix, float32
  covariance option, per-update caps on features, candidates and new SLAM points.

Ideas taken from the class's stage 2 presentations (`https://docs.google.com/presentation/d/1tKtsiXloznSCBHEXUKXklbLLHL0Vh6cfRV13j7qyrhs`):

| Idea | From | Used as |
|---|---|---|
| EKF: IMU predicts, small image patches correct; <= 24 patches and 5 saved poses; green-channel sparse reads; SIMD; per-frame work caps | Team 3 (goats of 116, 0.276 m at 406k) | the overall design of `vio_ekf` |
| MSCKF with clones; gravity estimated for in-flight starts; velocity prior against runaways when tracks starve | Team 7 (Quadrotor lovers), Team 4, Team 8 | gravity in the state, `P_VPRIOR_SIGMA` |
| Level the expensive frames across a cycle | Team 5 (Team Robot), Team 9 | split update (`P_SPLIT`), balanced frames (`P_BALANCE`) |
| Feature carry: a corner keeps its depth after its keyframe leaves the window | Team 5 | SLAM points (`P_SLAM`) |
| IMU noise model must match the simulated sensor (gyro ~30x, accel ~10x EuRoC) | Team 2 (Bayesically Lost) | noise densities measured from a public hover |
| Watchdog that recovers from filter blow-ups; budget governor | Team 8 (Avengers) | `P_WATCHDOG`, update caps |
| Every stage 2 flight starts in motion | Teams 4, 5, 8 | in-motion test crops (our own flight generation predates this: the stage 2 agile proxy) |

Not taken (different strategies, would be new work): learned velocity networks (Teams 4, 7, 8, 10), sliding-window
optimization with marginalization (Teams 5, 9), structural lines (Team 8), a probe submission that reads hidden-flight
statistics from the server's error report (Team 8; it costs an upload).

## Local data

`scripts/make_stage3_episodes.py` (+ `.sh`) simulates stage-3-like episodes with the pinned simulator: faster autopilot
(`scripts/stage3_autopilot.patch`, applied only while generating), the first 5 s cropped so the flight starts in motion,
FoV 105 ± 30°, and motion blur from averaging the 200 Hz renders over an exposure U(0, 50 ms) in linear light (the
simulator's camera hook). The public scene catalogs contain only ProcTHOR and HSSD houses, so there are no warehouse or
forest episodes; as a stand-in for larger scenes, `scripts/host_native.py` can scale any episode in space (`path@start:dur:k`:
positions and true accelerations x k, images unchanged), which is exactly the same flight in a k-times larger scene.

## Server results (Nov 26, 2026; `server.json`)

| Submission | Mean ATE | Peak fuel | On the frontier |
|---|---:|---:|---|
| `ekf_main` | 3.08 m | 1.1 M | no (goats: 1.5 m at 419k) |
| `ekf_ultra` | 4.0 m | 460k | no |
| `m_d` = `ekf_sliced` | 4.76 m | 230k | **yes** |

Other frontier points that day: Bayesically Lost 8.79 m at 81 fuel, `cpp_minimal` 7.55 m at 113 (the zero-output error of
the set is about 7.55 m), goats of 116 1.5 m at 419k, Bayesed Bots 0.7 m at 1.7 M, Team Robot 0.6 m at 4.1 M.

The server measures area in natural-log coordinates on both axes, so the open region is 113-419k fuel, where nothing
beats 7.55 m: `m_d` claims about ln(419/230) x ln(7.55/4.76) = 0.28. For comparison, `ekf_main` would need < 1.5 m to
claim anything, and about 1.2 m would claim only about 0.1. Hypothetical points: 100k at 4 m about 0.9, 20k at 4 m about 1.9.
`ekf_main`'s per-episode errors suggest the order rooms (12, mean 1.58 m), then 12 large-scene episodes (mean 4.6 m).

## Low-fuel EKF (`ekf_sliced`, Nov 26 afternoon)

`ekf_ultra` with 2 clones (`P_CLONES=2 P_MIN_OBS=2`) and these options (all off by default; `ekf_main` is unchanged):

- `P_DET_CAND`, `P_DET_REFINE`: sparse corner search (jittered candidate grid scored with a 5 x 5 Shi-Tomasi, hill
  climb). The dense search cost about 50-160k per frame.
- `P_FAST=2`: structured covariance propagation (scalar and skew blocks of the transition matrix, second-order bias
  blocks dropped), half-triangle velocity-prior and EKF covariance updates, branch-free clone removal (35k -> 9k),
  direct 2 x 2 green reads for windows and corner scores.
- `P_COV_DEFER`: covariance propagated only at clone frames over the accumulated interval (row building only reads the
  clone block, which propagation does not change; the velocity prior uses a one-frame-old covariance).
- `P_MEAN_FRAME`: mean propagated once per frame from interval sums. `P_MAX_CAND`: candidates per update.
- Also available: `P_VPRIOR_EVERY` (velocity prior on every k-th light frame), `P_POINT` (single green sample per
  pixel: cheaper but much less accurate from aliasing).

| Local | zero | `ekf_c2` (= submitted-day `e_c2`) | `ekf_sliced` |
|---|---:|---:|---:|
| s3 (16 x 45 s, sandbox) | 2.24 m | 1.88 m | 2.06 m |
| s3test (4 x 8 s, sandbox) | 2.23 m | 1.19 m | 0.93 m |
| agile proxy (4, sandbox) | 1.89 m | 0.59 m | 0.30 m |
| held-out scenes 88/150 (host) | 2.09 m | 1.84 m | 2.29 m |
| tune scenes x3 scale (host) | 7.16 m | 6.20 m | 5.64 m |
| held-out scenes x3 scale (host) | ~6.3 m | 5.53 m | 6.10 m |
| peak fuel (sandbox) | | 0.29 M | 0.20 M |

Server/local fuel ratio: about 1.1 (`ekf_ultra` 0.42 -> 0.46 M, `ekf_sliced` 0.20 -> 0.23 M).

Where the fuel goes now (s3 flights, by end-to-end removal): about 70k with no features (covariance about 30k on clone
frames, velocity prior about 25k on light frames, mean, clone handling, detection), plus about 12-15k per tracked feature
per frame (window, LK iterations at about 1k each, its share of the update). 8 features therefore cost about 100k; 6
features already lose accuracy (s3 2.48 m). Reaching about 100k needs fewer, cheaper features or a different estimator.
Note: the `P_DOUBLE` attribution (run a section twice) over-counts by about 2x in these builds; trust removal tests.
Small changes (even the first-frame corner search) move individual flights by up to about 1 m: compare on all sets.

## Cheap filter attempt (`native/vio_lite`, parked)

A 12-state filter (velocity, gravity, gyro bias, attitude error; no clones) whose visual input is the coplanarity of
feature bearings over a baseline plus a signed flow-magnitude row with an inverse-depth prior. Fixed along the way: a
sign ambiguity of the coplanarity (the signed flow row adds cheirality), attitude corrections not applied to the stored
history (`P_HISTCORR`), dense corner search cost. Measurement model verified with forced ground truth
(`scripts/host_lite_truth.py`, NIS < 1). Not robust: a fixed depth prior per feature is wrong for most features
(rooms span 0.5-5 m) and pulls the gyro bias (11-30 deg rotation error), so it is worse than zero output on the
blank-wall held-out scenes (3.3 m vs 2.1 m) at 75k median / 155k peak with 8 features. It would need per-feature depth
(what makes the EKF robust) and time-slicing to reach its intended 10-30k.

## Local results (WASM sandbox, default limits, mean unaligned ATE)

| Build | new stage-3-like (16 x 45 s) | stage-3-like test (4 x 8 s) | agile proxy, in-motion (4 x 7.5 s) | public, cropped in motion (10 x 30 s; deleted after the run, recreate in memory with `<hash>@15:30` specs) | agile proxy x2.5 scale (4) | public (10 x 60 s, hover start) | Peak fuel |
|---|---:|---:|---:|---:|---:|---:|---:|
| zero output | 2.24 m | 2.23 m | 1.89 m | 4.55 m | 4.72 m | 4.89 m | |
| `ekf_main` | 1.31 m | 0.76 m | 0.37 m | 0.73 m | 3.13 m | 1.60 m | 0.95 M |
| `ekf_lite` | 1.91 m | 0.78 m | 0.42 m | 0.73 m | 3.66 m | 1.77 m | 0.59 M |
| `ekf_ultra` | 1.56 m | 0.90 m | 0.58 m | 1.05 m | 3.38 m | 1.71 m | 0.44 M |
| `ekf_c3` | 1.83 m | 1.08 m | 0.31 m | 0.79 m | 3.77 m | 1.57 m | 0.96 M |
| `ekf_slam8b` | 3.59 m | 1.03 m | 0.27 m | 0.92 m | 1.83 m | 1.69 m | 1.39 M |
| `r4_clamp` | 6.68 m | 1.15 m | 1.00 m | 5.08 m | 2.15 m | 5.72 m | 2.50 M |

Builds (`bash scripts/build_stage3.sh`; the record with per-episode numbers and wasm hashes is `results/stage3/local.json`):

- `ekf_main`: 3 clones, up to 20 features, priors tuned on the new set's scenes 12 and 45 (velocity prior 3 m/s per frame,
  inverse-depth prior std 0.2 at 3 m, initial gyro bias std 0.01 rad/s, bias walk 1e-4). On the held-out scenes 88 and 150
  it scores 1.68 m (host) against 2.29 m before tuning and 2.09 m for zero output; those scenes are mostly blank walls.
- `ekf_lite` / `ekf_ultra`: 12 / 8 features, 3 / 2 features per update, 5 x 5 patches; same priors.
- `ekf_c3`: `ekf_main` before the prior tuning. `ekf_slam8b`: with 8 SLAM points; better on the scaled agile set, much
  worse on the new set (landmarks lock in the scale they are born with).
- `r4_clamp`: our stage 2 submission (4.13 m on the stage 2 server).

The generated flights average 0.3-0.65 m/s (ProcTHOR rooms limit the faster autopilot), slower than the 0.7-1.3 m/s
other teams measured for stage 2, so they understate the agility; the warehouse and forest stand-in is only the scaled set.

## What limits accuracy

1. Heading drift from a wrongly learned gyro bias on blank walls (20-140 deg over 45 s on the worst scenes); the
   tighter bias prior halves it on average but it is still the largest error.
2. Metric scale: with 0.15-0.3 s clone windows the accelerometer constrains scale weakly; the depth and velocity priors
   provide it indoors and are wrong for larger scenes (scaled sets). SLAM points and a linear visual-inertial
   initialization (`P_VI_INIT`) were tried and did not fix this on the realistic data.
3. 10k fuel: covariance filtering alone costs far more (propagation + tracking ~0.3 M per frame at 3 clones), so the
   1 m at 10k goal needs a different estimator class, not tuning.

## Dec 5-6: last-day submissions, real-world episodes

The TA added 13 real-world episodes to the evaluation set (now 37: the 24 synthetic + 13 real; the real camera FoV is
at the low end of the synthetic range) and every submission was re-scored: `m_d` 4.76 -> 3.9 m. Submissions of Dec 5
(37-episode set; server fuel about 1.06-1.10x local):

| Build | Defines on top of `ekf_sliced` | Mean ATE | Peak fuel |
|---|---|---:|---:|
| `m_d` (= `ekf_sliced`), re-scored | | 3.9 m | 230k |
| `y4` | `P_MARGIN=1 P_LK_ITERS=2` | 4.18 m | 201k |
| `k3e9` | y4 + `P_TPL_KEEP=3 P_TPL_ERR=0.9` | 4.33 m | 195k |
| `y8` | y4 + `P_MAX_FEAT=6 P_DETECT_BELOW=4` | 4.36 m | 180k |

All four are in the same area; parameter trims buy 5-10% fuel each and are now exhausted. **3 submissions remain in
total; stage 3 closes Dec 6, 23:59.**

## Dec 6: new fuel features (all default off; defaults reproduce earlier results)

`ekf_sliced` base defines: `P_SPLIT=2 P_TRI_ITERS=3 P_CHI2_FAST=4 P_DETECT_STEP=3 P_DETECT_CELLS=1 P_MARGIN=2
P_LK_ITERS=3 P_FLOATCOV=1 P_HALF=2 P_MAX_FEAT=8 P_DETECT_BELOW=6 P_MAX_UPDATE_FEAT=2 P_PHI_FRAME=1 P_CLONES=2 P_MIN_OBS=2
P_VPRIOR_SIGMA=3 P_RHO_SIGMA=0.2 P_INIT_BG=0.01 P_GYRO_WALK=1e-4 P_FAST=2 P_DET_CAND=9 P_DET_REFINE=1 P_MAX_CAND=3
P_MEAN_FRAME=1 P_COV_DEFER=1`.

- `P_TPL_KEEP`/`P_TPL_ERR`: a feature keeps its tracking template for up to N frames (refreshes staggered by id, early
  refresh when the match error passes the fraction of the loss threshold). About -1.1k per feature per frame.
- `P_COV_LAZY`/`P_COV_EVERY`/`P_COV_PHASE`: P stays at the time of the last covariance pass; new clones (pose rows of the
  pending Phi applied to P), the velocity prior (H = v rows of the pending Phi) and corrections (mapped by the pending
  Phi) are exact up to process noise, so the 32k covariance pass can run every 8 frames on a frame without updates.
- `P_BUDGET` (thousands): estimated fuel of the frame from work counts; MSCKF candidates after the first and detection
  cells run only while they fit. `P_VP_LATE=N`: velocity prior after tracking/rows, deferred up to N frames to fit the
  budget (never forced onto a clone frame). `P_TRACK_RETRY` (default 1), `P_COV_PHASE`, `P_VP_CLONE`: schedule options.
- `P_EVENTS=1` (diagnostics only): per-frame work counts replace the angular-velocity outputs;
  `scripts/fuel_events.py <events.wasm> <episodes>` fits unit costs (residual 3.8k): track 5k/feature, retry 1.4k,
  template refresh 1.9k, detection cell 12k, new feature 4.7k, velocity prior 35k, covariance pass 32k, MSCKF candidate
  19k, clone 20k, fixed 11k. Peaks were frames where detection + velocity prior/covariance + 2-3 candidates coincide.
  (The `P_DOUBLE` section-doubling attribution gives inconsistent numbers: do not use it.)

Local (sandbox; host for the x3 sets), not submitted:

| Build | s3 (16) | s3t (4) | agc (4) | Max fuel | tune3 / test3 (x3 scale, host) |
|---|---:|---:|---:|---:|---:|
| zero output | 2.24 | 2.23 | 1.89 | | 7.16 / ~6.3 |
| `m_d` | 2.06 | 0.93 | 0.30 | ~200k | 5.64 / 6.10 |
| `k3e9` | 1.75 | 1.43 | 0.40 | 177k | 5.31 / 5.73 |
| `w120` = k3e9 + `P_COV_LAZY=1 P_COV_EVERY=8 P_COV_PHASE=3 P_VP_LATE=3 P_BUDGET=120` | 1.93 | 1.35 | 0.43 | 140k | 6.72 / 6.19 |
| `w120l2` = same with `P_VP_LATE=2` | 1.91 | 1.27 | 0.43 | 144k | 6.12 / 6.49 |

Single flights move by up to 1 m with any change (chaotic in-flight starts), so differences under about 0.3 m on the
small sets are noise. The x3 sets are near zero output for every build.

## Dec 6: research and data checks for a bigger accuracy step

On the area formula, accuracy at low fuel is now worth far more than fuel: a point at about 150k with 3.0 m would add
roughly 0.4, a further fuel trim at current accuracy about 0.05. On the Nov 26 per-episode list of `ekf_main`, the
first 12 server episodes average 1.6 m and the last 12 average 4.6 m: if those are the warehouse/forest flights, large
scenes are about 75% of the synthetic error.

- Rotor drag (Leishman/Beard; Abeywardena et al. arXiv 1607.01486): negative on the synthetic data
  (`scripts/drag_check.py`: accelerometer residual vs body velocity, R^2 ~ 0). The 13 real-world episodes may well show
  drag (real quadrotors do); untested, no real data locally.
- Motion statistics (`scripts/accel_stats.py`): stage-3-like flights have 0.5-0.8 m/s^2 RMS acceleration, i.e. about
  0.5-1 m of acceleration-driven displacement per 2 s window, but only about 2 mm over the filter's 0.07 s clone
  window, which is why the depth and velocity priors decide the scale.
- Recommended next experiment (Campos et al., ICRA 2020 "Inertial-only optimization"; ORB-SLAM3 scale refinement): a
  long-window inertial scale fit beside the filter. Keyframes every ~0.2 s (filter position + IMU preintegration);
  every ~1 s solve s * (p_k - p_0) = v0 t_k + g t_k^2 / 2 + D_k over 2-5 s for (s, v0), then use the result as the mean
  of the velocity prior instead of zero (same 35k cost). Risk: tilt error leaks gravity (1 deg ~ 0.17 m/s^2 is fine,
  5 deg is not); gravity direction can be added to the fit. First check offline in Python on host runs (fitted scale vs
  true scale on s3 and the x3 sets). Alternatives: ORB-SLAM3-style 2-3 depth-prior hypotheses at the start, picked by
  IMU consistency; a global scene-scale state on the depth prior (Zhou et al., ECCV 2022, scale/shift of a depth prior).
- Not useful here: learned IMU-only odometry (IMO/Ex-IMO need thrust inputs), learned monocular depth (millions of fuel
  per frame), microcontroller VIO systems (hardware optical flow or LED markers).

## Dec 6 (night): scene-scale state (`P_SCALE_STATE`)

Analysis first (host, recorded filter states: `scripts/record_states.py`, `scripts/scale_fit_offline.py`):
- The long-window inertial scale fit is **negative**: fitted end velocity is worse than the filter's (s3 0.48 vs 0.36 m/s
  RMSE, x3 1.54 vs 1.34). With true positions + true rotation/gravity it works (0.10-0.29 m/s); the filter's ~1 deg tilt
  error leaks about as much acceleration as the flights have, as on Nov 14.
- Room error is velocity noise, not bias (slope of v_est on v_true 1.02, path 1.6x too long). x3 velocity is biased low
  (slope 0.66): the depth prior is too close. Yaw drift (15-70 deg, the yaw-axis gyro bias is not estimated) barely moves
  ATE: true bias + frozen bias gives rotation 1-4 deg but the same ATE (`GYRO_DEBIAS=1` in `host_native.py`).

`P_SCALE_STATE=1`: lambda = log depth scale in the EKF state (index 18); each feature's inverse-depth prior is
rho0 e^-lambda with std sigma0 e^-lambda, its rows get the column -rho_prior u. lambda separates scenes clearly
(rooms -0.35..+0.3, the same flights x3 +0.5..+1.55). On gentle flights (public set, ~0.1-0.2 m/s^2) lambda wanders
and inflates the path, so `P_SCALE_EXC=0.3` lets lambda learn only while the smoothed acceleration RMS (EMA 3 s)
exceeds 0.3 m/s^2 (public 0.15-0.27, s3 0.42-0.63, x3 1.2-1.8). Options that hurt: `P_SCALE_RES=1` (prior residual
term), `P_SCALE_VP=1`, `P_SCALE_PRED=1` (no gain), walk 0.1, `P_SCALE_LO=0`.

Host screen on the m_d (`ekf_sliced`) base (`BASE=work/md_base.txt bash scripts/scale_screen.sh ...`; sums of set means):

| Build | rooms (s3, s3 crops x2, s3t, agc, public) | big (x3, x2, x5, public x3) |
|---|---:|---:|
| m_d | 10.23 | 29.56 (x5 11.46, pub3 9.03) |
| + `P_SCALE_STATE=1 P_SCALE_SIG0=0.5 P_SCALE_WALK=0.05 P_SCALE_RES=0 P_SCALE_EXC=0.3` (`md_sc5g3`) | 10.21 | 25.52 (x5 9.99, pub3 6.97) |
| same, gate 0.4 | 9.61 | 27.39 |
| ungated (sigma0 0.5) | 11.94 (public 4.40) | 26.81 |

Sandbox (local): `md_sc5g3` s3 2.21 / s3t 1.06 / agc 0.32 m, peak 0.20 M (m_d rebuilt: 2.06 / 0.93 / 0.30, 0.20 M;
fuel traces +3-9k at the peak). sha256 `a116d4e032a2...` (`bash scripts/build_ekf_variant.sh md_sc5g3 $(cat
work/md_base.txt) P_SCALE_STATE=1 P_SCALE_SIG0=0.5 P_SCALE_WALK=0.05 P_SCALE_RES=0 P_SCALE_EXC=0.3`).

Lower-fuel bases (host screen sums rooms / big; sandbox s3 / s3t / agc and local peak fuel):

| Build | host rooms | host big | sandbox s3 | s3t | agc | peak |
|---|---:|---:|---:|---:|---:|---:|
| k3e9 | 10.23 | 28.97 | 1.75 | 1.43 | 0.40 | 176.9k |
| `k3e9_sc5g3` = k3e9 + the same scale options | 9.42 | 26.16 | 1.62 | 1.60 | 0.40 | 181.0k |
| y8 | 10.39 | 29.84 | 2.20 | 0.88 | 0.54 | 171.6k |
| `y8_sc5g3` | 10.92 | 27.41 | 2.39 | 0.93 | 0.53 | 181.7k |
| m_d (rebuilt) | 10.23 | 29.56 | 2.06 | 0.93 | 0.30 | 196.6k |
| `md_sc5g3` | 10.21 | 25.52 | 2.21 | 1.06 | 0.32 | 204.1k |

sha256: `k3e9_sc5g3` 901d3ebc70b4..., `md_sc5g3` a116d4e032a2..., `y8_sc5g3` b557eaa59749.... Server fuel has been
1.10-1.17x local, so `k3e9_sc5g3` should land near 200k and `md_sc5g3` near 235-240k. `y8_sc5g3` is dominated by
`k3e9_sc5g3` locally (its peak rose by 10k).

**Server (Dec 6, 2:32 am): `k3e9_sc5g3` ("k3e9-scalestate-g0.3") 3.65 m / 202.3k**, Sim(3) 1.68 m, median 2.9 m,
velocity RMSE 0.49 m/s; server tag "Best solution", claimed area 0.159%. Against k3e9 (4.33 m / 195k) that is
-0.68 m for +7k fuel. Split: first 24 episodes (synthetic, 1200 frames) 4.65 m, last 13 (real) 1.82 m. The worst
episodes are still synthetic (3cc7fd3d0bae 10.6, 72bef50e78e6 9.77, f141220807fd 8.49, c31ed49113cd 7.88 m).
Per-episode numbers: `server.json`. The user judged it a modest change and asked for a fresh approach (next branch).

## Dec 6 (early morning, branch `victor/stage3-fresh`): fresh start, IMU-only heading build

**Why this direction.** Our score is the area of our single best point. On the 37-episode plot the baseline frontier
sits near the zero-output level (about 6 m) from 113 fuel up to about 250-350k fuel, then drops to goats' ~1.25 m at
~430k. An estimator that beats zero output at ~1k fuel claims that whole band: at 5.0 m it would be about 0.4% of the
rectangle, at 5.3 m about 0.26%, against 0.159% for `k3e9_sc5g3` (break-even near 5.4-5.5 m). The class slides (stage 1)
point the same way: goats' 302-fuel IMU-only estimator exploited the autopilot, which turns to face each waypoint and
then flies forward ("No GPS No Problem" slides: heading target clipped 0.25 rad ahead, speed scaled by cos^2 of
heading error). Caveat from the user: stage 1 teams that tuned to the public flights lost accuracy on the harder
private ones (goats 0.41 -> 0.54 m), so everything below is judged on our own stage-3-like agile flights and as a
ratio to zero output, not on the public set.

**Model** (`native/imu_heading`, 778 fuel/frame peak in the sandbox, empty module 113): gyro-integrated rotation
(camera axes, one increment per frame), up = direction of the summed rotated specific force since the start,
position advances at `P_V0` m/s along the horizontal projection of the camera axis, times max(0, 1 - |yaw rate| /
`P_TURN`) (smoothed). `P_DETECT=1`: it only moves when the config looks synthetic (exact axis-permutation
`T_cam_imu`, zero translation, cx = 159.5, cy = 119.5); otherwise it reports the start position (zero output), so
the 13 real-world episodes cannot do worse than zero output if their camera does not face the direction of travel.
Offline prototype with oracles: `scripts/imu_heading.py`; host sweep: `scripts/heading_sweep.sh`; build:
`scripts/build_heading_variant.sh <name> P_V0=0.45 P_TURN=1.0`.

Sandbox (`h45t1` = `P_V0=0.45 P_TURN=1.0`, sha256 `ec5a49f73af8f19b...`), mean unaligned ATE:

| | s3 (16 x 45 s rooms) | s3t (4) | agc (4) | x25 (4, x2.5 scale) | public cropped (10 x 25 s, host) |
|---|---:|---:|---:|---:|---:|
| zero output | 2.241 | 2.227 | 1.886 | 4.715 | 3.320 |
| `h45t1` (778 fuel) | 1.748 | 1.333 | 0.557 | 3.070 | 1.157 |
| ratio | 0.78 | 0.60 | 0.30 | 0.65 | 0.35 |
| `k3e9_sc5g3` (EKF, 181k local) | 1.62 | 1.60 | 0.40 | | |

Findings (host, `scripts/imu_heading.py`):
- The direction of travel is close to the camera's horizontal forward axis: median angle 2.5-15 deg; but 4-29% of the
  distance on s3 is flown more than 30 deg off, and up to 23% backwards (ProcTHOR-150 flights).
- The optimum speed is flat: V0 0.25-0.5 all give 0.53-0.62 mean ratio over 5 sets; the turn slowdown helps s3.
- Oracles (V0 0.45, turn 1.0): true rotation or true gyro bias change nothing (s3 1.73 -> 1.71); true speed alone
  1.70, true direction alone 1.50, both 0.64. The cheap model is at its ceiling: only full VIO adds more.
- Negative: IMU speed observer (integrated forward acceleration with a leak; with or without a Mahony tilt filter)
  blows up on 45 s flights (s3 3-7 m) from gyro tilt drift, helps only on short x2.5 flights; a lead angle
  proportional to yaw rate (velocity leads heading in turns, correlation 0.73) gains 1-3%; speed decaying with time,
  no gain.
- Negative for the 200k EKF: `P_VP_FWD` (velocity prior mean along the horizontal forward axis, new option, default
  off) helps the scaled sets (big-sum 26.2 -> 22.7-25.1) but hurts s3 (1.63 -> 1.80-2.34) and public.

**Fast IMU-only flights** (`scripts/sim_imu_only.sh <out> <seconds> "<scene>|<seed>" ...`): the same simulator,
agile autopilot patch, crop and FoV draw as `make_stage3_episodes.sh`, but rendered at 16 x 12 with a huge frame
stride and black stored frames, so 4 x 65 s flights take seconds instead of hours. Only for IMU-only work. Held-out
check on 40 such 60 s flights in 10 scenes never used for tuning (`work/data/imu60a`): `h45t1` 1.775 m vs zero output
2.399 m (ratio 0.74); without the turn slowdown 2.26 m; V0 0.35 / 0.6: 1.80 / 1.89 m; turn variants 1.76-1.87 m (flat,
not tuned further). A leaky vertical-velocity integrator hurts (ratio 0.86-1.5).
Test set, untouched until the settings were fixed (`work/data/imu60b`, 116 flights, 29 more scenes): `h45t1` 1.927 m
vs zero output 2.594 m (ratio 0.74; per flight: median 0.74, p90 1.05, worst 1.5, 18 of 116 worse than zero).
Robustness to the autopilot (the private settings are unknown): 40 flights with the **default** autopilot
(`NOPATCH=1`, mean speed 0.28 m/s vs 0.55 for our agile patch): `h45t1` 1.894 vs zero 2.399 (ratio 0.79; V0 0.35
would give 0.61); x2.5-scaled fast flights (1.24 m/s): 0.65. V0 = 0.45 beats zero output across that range.

`h45t1s` = `h45t1` with a SIMD IMU sum and a looser synthetic test (`P_DETECT=1`: centred cx, cy **or** an exact
axis-permutation `T_cam_imu` with zero translation; wrongly zeroing synthetic episodes would lose the whole gain, wrongly
moving a real one costs little): identical outputs on all local sets, **691 fuel/frame** in the sandbox, 144/144
episodes completed (s3 1.748, s3t 1.333, agc 0.557, x25 3.070, held-out imu60b 1.927 m). Hedges: `h45t1s_all`
(`P_DETECT=0`, moves on every config), `h45t1s_strict` (`P_DETECT=2`, both signals required).

`h45t1b` (**recommended**, sha256 `eb3b6165e86b9c82...`) = `h45t1s` computed in current camera axes (`P_BODY=1`,
default: the summed specific force is carried as U <- dR^T U + f, forward = e_z, the velocity is the output twist,
and a hard-coded path for the standard synthetic mount): per-episode ATE within 0.001 m of `h45t1s` on 56 flights,
identical sandbox means on all 144 episodes, **636 fuel/frame**. Hedges `h45t1b_all` (`c5e79cf16d7bcd53...`) and
`h45t1b_strict` (`756bef7f01e2d143...`). The rest of the cost is the stack machine's local.get overhead around about
160 arithmetic operations; further trims would gain little area.

Expected server result for `h45t1` (estimate, not measured): if zero output is about 6.0 m on the 37 episodes and
the real episodes get zero output, a synthetic ratio of 0.65-0.85 gives about 4.7-5.3 m at about 850 fuel
(server fuel has been 1.06-1.17x local). The real-episode zero-output numbers will also come back in the per-episode
table, which is useful for the last submission. Hashes: see the AGENTS.md handoff (Dec 6 early morning).

## Dec 6 (afternoon): heading build on the server (negative), last-upload candidate

**Server: `h45t1b` ("imu-heading-v045-turn1") 7.69 m / 636 fuel**, not on the frontier (`cpp_minimal`, zero output,
is 5.89 m / 113). The 13 real episodes got zero output as designed (mean 2.82 m, which is also their zero-output
error). The 24 synthetic episodes averaged 10.34 m against an implied zero-output mean of 7.55 m: ratio 1.37 on the
private flights against 0.74 on our held-out flights. The private autopilot/flights do not follow the face-the-waypoint,
fly-forward pattern our generator produces (or are much faster), so the idea is dropped. Per-episode numbers: `server.json`.

Known zero-output errors of the 13 real episodes vs `k3e9_sc5g3`: the EKF is better on 10, worse on 3 (the long
2332/2400/1314-frame ones: 3.14 vs 1.72, 2.76 vs 2.62, 2.57 vs 1.90 m). Not used for tuning.

Host screen on `k3e9_sc5g3` (`BASE=work/k3e9sc_base.txt bash scripts/scale_screen.sh`, sums of set means, base 9.42 / 26.16):
- Noise floor: `P_SCALE_WALK=0.0501` 9.30 / 26.18, `P_SCALE_SIG0=0.501` 9.17 / 26.01.
- Scale/prior options, all within noise or trading rooms for big scenes: gate 0.25 9.35/26.38, gate 0.35 9.78/26.14,
  sigma0 0.7 9.35/27.45, walk 0.08 9.10/26.95, walk 0.03 9.15/27.05, depth prior 3.5 m 10.53/25.80, velocity prior 2
  9.61/28.51, 4 11.13/25.53, tau 2 s 9.44/26.35, clamp 1.5 identical.
- Fuel trims cost accuracy beyond noise: lazy covariance alone 10.59/27.99; lazy + `P_VP_LATE=2 P_BUDGET=120`
  10.16/29.08; same with budget 160 10.19/27.46; `P_VP_LATE=2 P_BUDGET=140` 11.02/27.96; lazy + budget 90 + 6 features 13.21/28.04.

Sandbox (s3 / s3t / agc, local peak): `k3e9_sc5g3` 1.63 / 1.60 / 0.40 m, 181k; **`sc_w120`** (= `k3e9_sc5g3` +
`P_COV_LAZY=1 P_COV_EVERY=8 P_COV_PHASE=3 P_VP_LATE=2 P_BUDGET=120`, sha256 `4207698e60a9dda0...`) 1.87 / 1.20 / 0.44 m,
147k; `sc_w150` 5.17 (one flight diverged) / 1.40 / 0.49 m, 166k.

Last-upload arithmetic: the current score (0.159%) is matched at about 164k (server estimate for `sc_w120`, 1.12x
local as for `k3e9_sc5g3`) by a mean ATE of about 4.06 m. The host screens suggest +8-11% error, i.e. 3.9-4.05 m: a
coin flip with a small upside (about 0.177% at 3.9 m). A miss costs nothing (score = best single submission).

**Server: `sc_w120` 4.67 m / 171.8k** (server fuel 1.17x local), above break-even. Stage 3 closed with `k3e9_sc5g3`
(3.65 m / 202.3k, 0.159%) as the final score. Presentation: the team's stage 3 Google Slides deck (9 slides).

## Next steps (Dec 6 morning: 2 submissions left)

1. Submit `work/heading/h45t1b.wasm` (636 fuel local, about 680-750 on the server; `h45t1s` is the same model at 691). It replaces our score only if it
   is better: our score is the best single submission, so a miss costs only the upload.
2. Read its per-episode table: the 13 real episodes (last 13 rows) get zero output, so their ATE is their zero-output
   error and their velocity RMSE is their RMS speed (the twist is zero). The first 24 rows are the heading model on the
   synthetic flights.
3. Last submission, by outcome:
   - Heading mean below ~5.4 m (beats 0.159%): it is the best point. If the real episodes' zero-output errors are
     large (say > 3 m) and their RMS speed suggests forward flight, `h45t1b_all` (heading on every episode) is the
     natural gamble; otherwise keep the score and spend the last upload on whichever of `h45t1b_all` or an EKF build
     has more upside.
   - If the synthetic rows are near or above zero output (e.g. the private autopilot does not face its direction of
     travel): drop the heading idea; the EKF line (`k3e9_sc5g3`, 3.65 m / 202k) stays the score, and `md_sc5g3` or a
     cheaper EKF are the remaining options.
   - If every row equals zero output (detection failed on the synthetic configs): `h45t1b_all`.
- Older items: long-window inertial scale fit (negative, see above); `w120`/`w120l2` low-fuel EKF builds are built
  locally (about 150-160k on the server expected).
