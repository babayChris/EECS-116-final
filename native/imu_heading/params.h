// IMU-only heading x speed estimator: every option. Override with -D or scripts/build_heading_variant.sh.
#ifndef P_V0
#define P_V0 0.35          // assumed horizontal speed along the camera's forward direction (m/s)
#endif
#ifndef P_TURN
#define P_TURN 0.0         // > 0: speed x max(0, 1 - |yaw rate| / P_TURN) (rad/s); 0 = constant speed
#endif
#ifndef P_TURN_A
#define P_TURN_A 0.2       // per-frame smoothing of |yaw rate|
#endif
#ifndef P_DETECT
#define P_DETECT 1         // move only when the config looks synthetic: 1 = centred cx, cy OR exact axis-permutation T_cam_imu
                           // with zero translation; 2 = both; 0 = always move
#endif
#ifndef P_V0_OTHER
#define P_V0_OTHER 0.0     // speed used when the config does not look synthetic (0 = report the start position)
#endif
#ifndef P_BODY
#define P_BODY 1           // 1: the model in current camera axes (cheaper, same outputs up to rounding); 0: world-axes version
#endif
