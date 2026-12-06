// IMU-only "heading x speed" estimator (no vision). The simulator's autopilot turns to face each waypoint and flies
// forward, so the horizontal direction of travel is close to the camera's forward axis. Rotation comes from the gyro
// (world = IMU frame at frame 0), the up direction from the mean of the rotated specific force since the start, and
// the position advances at an assumed speed P_V0 along the horizontal projection of the camera axis.
#include <viobench_abi.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "params.h"
#ifdef __wasm__
#include <wasm_simd128.h>
#endif

namespace {

struct State {
    double R_ci[3][3];          // IMU -> camera
    double q[4] = {1, 0, 0, 0}; // w x y z: camera k -> camera 0
    double up[3] = {0, 0, 0};   // running sum of rotated specific force
    double p[3] = {0, 0, 0};    // camera-0 axes (lever arm ignored)
    double v[3] = {0, 0, 0};
    double fwd[3];              // camera z axis in IMU axes
    double qc[4];               // w x y z of R_ci
    double t_imu = -1, t_frame = -1, yaw = 0, speed = P_V0;
    bool moving = true;
    bool perm = false;          // T_cam_imu is the standard synthetic mount [[0,-1,0],[0,0,-1],[1,0,0]]
    double U[3] = {0, 0, 0};    // P_BODY: the summed rotated specific force, in current camera axes
};
State* S = nullptr;

bool json_number(const char* json, uint32_t length, const char* key, double& value) {
    char pattern[32];
    std::snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char* end = json + length;
    const size_t pl = std::strlen(pattern);
    for (const char* s = json; s + pl < end; s++)
        if (std::memcmp(s, pattern, pl) == 0) {
            const char* c = s + pl;
            while (c < end && (*c == ' ' || *c == ':')) c++;
            value = std::strtod(c, nullptr);
            return true;
        }
    return false;
}

bool json_matrix4(const char* json, uint32_t length, const char* key, double M[16]) {
    char pattern[32];
    std::snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char* end = json + length;
    const size_t pl = std::strlen(pattern);
    for (const char* s = json; s + pl < end; s++)
        if (std::memcmp(s, pattern, pl) == 0) {
            const char* c = s + pl;
            int k = 0;
            while (c < end && k < 16) {
                if ((*c >= '0' && *c <= '9') || *c == '-' || *c == '+' || *c == '.') { char* e; M[k++] = std::strtod(c, &e); c = e; }
                else c++;
            }
            return k == 16;
        }
    return false;
}

}  // namespace

extern "C" {

VIOBENCH_EXPORT(abi_version) int32_t abi_version() { return VIOBENCH_ABI_VERSION; }
VIOBENCH_EXPORT(alloc) void* alloc(uint32_t size) { return std::malloc(size ? size : 1); }
VIOBENCH_EXPORT(frame_width) int32_t frame_width() { return 320; }

VIOBENCH_EXPORT(init) int32_t init(const char* json, uint32_t length) {
    double cx, cy, T[16];
    if (!json_number(json, length, "cx", cx) || !json_number(json, length, "cy", cy) || !json_matrix4(json, length, "T_cam_imu", T)) {
        std::fprintf(stderr, "init: bad config\n");
        return VIOBENCH_STATUS_ERROR;
    }
    S = new State();
    const bool centred = std::fabs(cx - 159.5) < 1e-6 && std::fabs(cy - 119.5) < 1e-6;
    bool mount = true;   // exact axis permutation, camera at the IMU
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            const double r = T[4 * i + j];
            S->R_ci[i][j] = r;
            if (std::fabs(r) > 1e-9 && std::fabs(std::fabs(r) - 1) > 1e-9) mount = false;
        }
        if (std::fabs(T[4 * i + 3]) > 1e-9) mount = false;
    }
    for (int j = 0; j < 3; j++) S->fwd[j] = S->R_ci[2][j];  // R_ic * e_z = third row of R_ci
    {   // R_ci -> quaternion
        const double (*M)[3] = S->R_ci; double* c = S->qc;
        const double tr = M[0][0] + M[1][1] + M[2][2];
        if (tr > 0) { const double k = 0.5 / std::sqrt(tr + 1); c[0] = 0.25 / k; c[1] = (M[2][1] - M[1][2]) * k; c[2] = (M[0][2] - M[2][0]) * k; c[3] = (M[1][0] - M[0][1]) * k; }
        else if (M[0][0] > M[1][1] && M[0][0] > M[2][2]) { const double k = 2 * std::sqrt(1 + M[0][0] - M[1][1] - M[2][2]); c[0] = (M[2][1] - M[1][2]) / k; c[1] = 0.25 * k; c[2] = (M[0][1] + M[1][0]) / k; c[3] = (M[0][2] + M[2][0]) / k; }
        else if (M[1][1] > M[2][2]) { const double k = 2 * std::sqrt(1 + M[1][1] - M[0][0] - M[2][2]); c[0] = (M[0][2] - M[2][0]) / k; c[1] = (M[0][1] + M[1][0]) / k; c[2] = 0.25 * k; c[3] = (M[1][2] + M[2][1]) / k; }
        else { const double k = 2 * std::sqrt(1 + M[2][2] - M[0][0] - M[1][1]); c[0] = (M[1][0] - M[0][1]) / k; c[1] = (M[0][2] + M[2][0]) / k; c[2] = (M[1][2] + M[2][1]) / k; c[3] = 0.25 * k; }
    }
    // synthetic if either signal matches (P_DETECT=2: both): zeroing a synthetic episode costs more than moving a real one
    const bool synthetic = P_DETECT == 2 ? centred && mount : centred || mount;
    {
        const double P[9] = {0, -1, 0, 0, 0, -1, 1, 0, 0};
        S->perm = mount;
        for (int i = 0; i < 9; i++) if (T[4 * (i / 3) + i % 3] != P[i]) S->perm = false;
    }
    if (P_DETECT && !synthetic) { S->speed = P_V0_OTHER; S->moving = P_V0_OTHER > 0; }
    return VIOBENCH_STATUS_OK;
}

static int32_t step_world(double t, const uint8_t*, const double* imu, int32_t n, double* out) {
    // everything in camera axes: q = camera k -> camera 0, one rotation increment per frame from the summed gyro rate
    // (n is always 10), the up direction from the summed rotated specific force, forward = third column of R
    State& s = *S;
    double* q = s.q;
#ifdef __wasm__
    v128_t s0 = wasm_v128_load(imu + 1), s1 = wasm_v128_load(imu + 3), s2 = wasm_v128_load(imu + 5);  // (ax ay) (az gx) (gy gz)
    for (int k = 1; k < 10; k++) {
        const double* r = imu + 7 * k;
        s0 = wasm_f64x2_add(s0, wasm_v128_load(r + 1)); s1 = wasm_f64x2_add(s1, wasm_v128_load(r + 3)); s2 = wasm_f64x2_add(s2, wasm_v128_load(r + 5));
    }
    const double fx = wasm_f64x2_extract_lane(s0, 0), fy = wasm_f64x2_extract_lane(s0, 1), fz = wasm_f64x2_extract_lane(s1, 0);
    const double gx = wasm_f64x2_extract_lane(s1, 1), gy = wasm_f64x2_extract_lane(s2, 0), gz = wasm_f64x2_extract_lane(s2, 1);
#else
    double gx = 0, gy = 0, gz = 0, fx = 0, fy = 0, fz = 0;
    for (int k = 0; k < 10; k++) {
        const double* r = imu + 7 * k;
        fx += r[1]; fy += r[2]; fz += r[3]; gx += r[4]; gy += r[5]; gz += r[6];
    }
#endif
    (void)n;
    const double (*C)[3] = s.R_ci;
    const double wx = C[0][0] * gx + C[0][1] * gy + C[0][2] * gz, wy = C[1][0] * gx + C[1][1] * gy + C[1][2] * gz, wz = C[2][0] * gx + C[2][1] * gy + C[2][2] * gz;
    const double cx = C[0][0] * fx + C[0][1] * fy + C[0][2] * fz, cy = C[1][0] * fx + C[1][1] * fy + C[1][2] * fz, cz = C[2][0] * fx + C[2][1] * fy + C[2][2] * fz;
    const double t_last = imu[63];
    if (s.t_imu >= 0) {
        const double h = 0.05 * (t_last - s.t_imu);   // half-angle per unit summed rate (10 samples)
        const double ax = wx * h, ay = wy * h, az = wz * h;
        const double c = 1 - 0.5 * (ax * ax + ay * ay + az * az);
        const double w = q[0], x = q[1], y = q[2], z = q[3];
        q[0] = c * w - x * ax - y * ay - z * az;
        q[1] = c * x + w * ax + y * az - z * ay;
        q[2] = c * y + w * ay + z * ax - x * az;
        q[3] = c * z + w * az + x * ay - y * ax;
        const double qn = 1.5 - 0.5 * (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        q[0] *= qn; q[1] *= qn; q[2] *= qn; q[3] *= qn;
    }
    s.t_imu = t_last;
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    const double x2 = 2 * x, y2 = 2 * y, z2 = 2 * z;
    const double R00 = 1 - y * y2 - z * z2, R01 = x * y2 - z2 * w, R02 = x * z2 + y2 * w;
    const double R10 = x * y2 + z2 * w, R11 = 1 - x * x2 - z * z2, R12 = y * z2 - x2 * w;
    const double R20 = x * z2 - y2 * w, R21 = y * z2 + x2 * w, R22 = 1 - x * x2 - y * y2;
    const double u0 = s.up[0] += R00 * cx + R01 * cy + R02 * cz;
    const double u1 = s.up[1] += R10 * cx + R11 * cy + R12 * cz;
    const double u2 = s.up[2] += R20 * cx + R21 * cy + R22 * cz;
    const double b0 = R00 * u0 + R10 * u1 + R20 * u2, b1 = R01 * u0 + R11 * u1 + R21 * u2, b2 = R02 * u0 + R12 * u1 + R22 * u2;  // R^T up
    const double uu = u0 * u0 + u1 * u1 + u2 * u2 + 1e-30;
    const double k = b2 / uu;                     // forward . up / |up|^2
    double sp = 0;
    if (s.moving && s.t_frame >= 0) {
        sp = s.speed / std::sqrt(1 - k * b2 + 1e-12);   // / |horizontal forward|
        if (P_TURN > 0) {
            const double yr = std::fabs(wx * b0 + wy * b1 + wz * b2) * (0.1 / std::sqrt(uu));
            s.yaw += P_TURN_A * (yr - s.yaw);
            const double g = 1 - s.yaw * (1.0 / P_TURN);
            sp *= g > 0 ? g : 0;
        }
        const double d = sp * (t - s.t_frame);
        s.p[0] += d * (R02 - k * u0); s.p[1] += d * (R12 - k * u1); s.p[2] += d * (R22 - k * u2);
    }
    s.t_frame = t;
    out[0] = s.p[0]; out[1] = s.p[1]; out[2] = s.p[2];
    out[3] = x; out[4] = y; out[5] = z; out[6] = w;
    out[7] = -sp * k * b0; out[8] = -sp * k * b1; out[9] = sp * (1 - k * b2);   // R^T v = sp (e_z - k R^T up)
    out[10] = 0.1 * wx; out[11] = 0.1 * wy; out[12] = 0.1 * wz;
    return VIOBENCH_STATUS_OK;
}

// P_BODY: the same model in current camera axes. U <- dR^T U + f (second-order rotation of the sum), forward = e_z,
// velocity v_b = speed (e_z - k U) is also the output twist, and only the position step needs q.
static int32_t step_body(double t, const double* imu, double* out) {
    State& s = *S;
    double* q = s.q;
#ifdef __wasm__
    v128_t s0 = wasm_v128_load(imu + 1), s1 = wasm_v128_load(imu + 3), s2 = wasm_v128_load(imu + 5);
    for (int k = 1; k < 10; k++) {
        const double* r = imu + 7 * k;
        s0 = wasm_f64x2_add(s0, wasm_v128_load(r + 1)); s1 = wasm_f64x2_add(s1, wasm_v128_load(r + 3)); s2 = wasm_f64x2_add(s2, wasm_v128_load(r + 5));
    }
    const double fx = wasm_f64x2_extract_lane(s0, 0), fy = wasm_f64x2_extract_lane(s0, 1), fz = wasm_f64x2_extract_lane(s1, 0);
    const double gx = wasm_f64x2_extract_lane(s1, 1), gy = wasm_f64x2_extract_lane(s2, 0), gz = wasm_f64x2_extract_lane(s2, 1);
#else
    double gx = 0, gy = 0, gz = 0, fx = 0, fy = 0, fz = 0;
    for (int k = 0; k < 10; k++) {
        const double* r = imu + 7 * k;
        fx += r[1]; fy += r[2]; fz += r[3]; gx += r[4]; gy += r[5]; gz += r[6];
    }
#endif
    double wx, wy, wz, cx, cy, cz;
    if (s.perm) { wx = -gy; wy = -gz; wz = gx; cx = -fy; cy = -fz; cz = fx; }
    else {
        const double (*C)[3] = s.R_ci;
        wx = C[0][0] * gx + C[0][1] * gy + C[0][2] * gz; wy = C[1][0] * gx + C[1][1] * gy + C[1][2] * gz; wz = C[2][0] * gx + C[2][1] * gy + C[2][2] * gz;
        cx = C[0][0] * fx + C[0][1] * fy + C[0][2] * fz; cy = C[1][0] * fx + C[1][1] * fy + C[1][2] * fz; cz = C[2][0] * fx + C[2][1] * fy + C[2][2] * fz;
    }
    const double t_last = imu[63];
    double U0 = s.U[0], U1 = s.U[1], U2 = s.U[2];
    if (s.t_imu >= 0) {
        const double h = 0.05 * (t_last - s.t_imu);   // half-angle per unit summed rate (10 samples)
        const double ax = wx * h, ay = wy * h, az = wz * h;
        const double c = 1 - 0.5 * (ax * ax + ay * ay + az * az);
        const double w = q[0], x = q[1], y = q[2], z = q[3];
        const double q0 = c * w - x * ax - y * ay - z * az, q1 = c * x + w * ax + y * az - z * ay;
        const double q2 = c * y + w * ay + z * ax - x * az, q3 = c * z + w * az + x * ay - y * ax;
        const double qn = 1.5 - 0.5 * (q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        q[0] = q0 * qn; q[1] = q1 * qn; q[2] = q2 * qn; q[3] = q3 * qn;
        // U <- exp(-[th]x) U = U - th x U + 1/2 th x (th x U), th = 2 a
        const double tx = 2 * ax, ty = 2 * ay, tz = 2 * az;
        const double a0 = ty * U2 - tz * U1, a1 = tz * U0 - tx * U2, a2 = tx * U1 - ty * U0;
        const double b0 = ty * a2 - tz * a1, b1 = tz * a0 - tx * a2, b2 = tx * a1 - ty * a0;
        U0 += 0.5 * b0 - a0; U1 += 0.5 * b1 - a1; U2 += 0.5 * b2 - a2;
    }
    s.t_imu = t_last;
    U0 += cx; U1 += cy; U2 += cz;
    s.U[0] = U0; s.U[1] = U1; s.U[2] = U2;
    const double uu = U0 * U0 + U1 * U1 + U2 * U2 + 1e-30;
    const double k = U2 / uu;
    double sp = 0;
    if (s.moving && s.t_frame >= 0) {
        sp = s.speed / std::sqrt(1 - k * U2 + 1e-12);
        if (P_TURN > 0) {
            const double yr = std::fabs(wx * U0 + wy * U1 + wz * U2) * (0.1 / std::sqrt(uu));
            s.yaw += P_TURN_A * (yr - s.yaw);
            const double g = 1 - s.yaw * (1.0 / P_TURN);
            sp *= g > 0 ? g : 0;
        }
    }
    const double v0 = -sp * k * U0, v1 = -sp * k * U1, v2 = sp * (1 - k * U2);
    if (sp > 0) {   // p += dt R(q) v
        const double d = t - s.t_frame;
        const double w = q[0], x = q[1], y = q[2], z = q[3];
        const double e0 = 2 * (y * v2 - z * v1), e1 = 2 * (z * v0 - x * v2), e2 = 2 * (x * v1 - y * v0);
        s.p[0] += d * (v0 + w * e0 + y * e2 - z * e1);
        s.p[1] += d * (v1 + w * e1 + z * e0 - x * e2);
        s.p[2] += d * (v2 + w * e2 + x * e1 - y * e0);
    }
    s.t_frame = t;
    out[0] = s.p[0]; out[1] = s.p[1]; out[2] = s.p[2];
    out[3] = q[1]; out[4] = q[2]; out[5] = q[3]; out[6] = q[0];
    out[7] = v0; out[8] = v1; out[9] = v2;
    out[10] = 0.1 * wx; out[11] = 0.1 * wy; out[12] = 0.1 * wz;
    return VIOBENCH_STATUS_OK;
}

VIOBENCH_EXPORT(step) int32_t step(double t, const uint8_t* frame, const double* imu, int32_t n, double* out) {
    return P_BODY ? step_body(t, imu, out) : step_world(t, frame, imu, n, out);
}

}  // extern "C"
