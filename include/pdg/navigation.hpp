// Error-state Kalman filter: sensor readings in, estimated state out.
//
//   predict (200 Hz)  integrate the IMU: attitude, velocity, position
//   correct (10 Hz)   GNSS position and velocity
//   correct (40 Hz)   radar height
//
// The filter estimates the error of the state. The errors are small, so the linear Kalman
// equations hold and the attitude error needs 3 numbers instead of a quaternion.
#pragma once

#include <array>
#include <cmath>

#include "pdg/sensors.hpp"

namespace pdg {

class Navigation {
public:
    // The 19 error states (truth minus estimate).
    enum { P = 0, V = 3, A = 6, BG = 9, BA = 12, OG = 15, OR = 18, N = 19 };
    // position, velocity, attitude (inertial axes), gyro bias, accelerometer bias, GNSS offset, radar offset

    Navigation(const RocketParams& rocket, const SensorErrors& e, std::uint64_t seed, int id)
        : rocket_(rocket), e_(e), sensors_(e, seed, id) {}

    void start(const State& truth, bool useGnssAndRadar = true) {
        aided_ = useGnssAndRadar;
        count_ = 0;
        x_ = truth;
        double a[3];
        for (int j = 0; j < 3; ++j) {
            x_[iR + j] += sensors_.noise(e_.startPos);
            x_[iV + j] += sensors_.noise(e_.startVel);
            a[j] = sensors_.noise(j < 2 ? e_.startTilt : e_.startYaw);
        }
        rotateInertial(a);

        // A tilted or badly scaled accelerometer looks like a bias under steady thrust.
        const double accBias = std::hypot(e_.accBias, 15.0 * std::hypot(e_.misalign, e_.accScale));
        for (auto& row : C_) row.fill(0.0);
        for (int j = 0; j < 3; ++j) {
            setSigma(P + j, e_.startPos);
            setSigma(V + j, e_.startVel);
            setSigma(A + j, j < 2 ? e_.startTilt : e_.startYaw);
            setSigma(BG + j, e_.gyroBias);
            setSigma(BA + j, accBias);
            setSigma(OG + j, j < 2 ? e_.gnssOffset : e_.gnssOffsetUp);
        }
        setSigma(OR, e_.radarOffset);
        correct(truth);
    }

    // Call after every simulator step. The truth is only used to make sensor readings.
    void step(const State& before, const State& now, const Vec3& thrust, double dt) {
        predict(sensors_.imu(before, now, rocket_.g, dt), thrust, dt);
        ++count_;
        correct(now);
    }

    const State& estimate() const { return x_; }

    // For checking only: error (truth minus estimate) and the sigma of the filter, first 12 states.
    void check(const State& truth, double* error, double* sigma) const {
        const double back[4] = {x_[iQ], -x_[iQ + 1], -x_[iQ + 2], -x_[iQ + 3]};
        double dq[4];
        quatMul(&truth[iQ], back, dq);
        for (int j = 0; j < 3; ++j) {
            error[P + j] = truth[iR + j] - x_[iR + j];
            error[V + j] = truth[iV + j] - x_[iV + j];
            error[A + j] = 2.0 * dq[j + 1] * (dq[0] < 0 ? -1.0 : 1.0);
            error[BG + j] = sensors_.gyroBias()[j] - gyroBias_[j];
        }
        for (int i = 0; i < 12; ++i) sigma[i] = std::sqrt(C_[i][i]);
    }

private:
    static constexpr int kRadarEvery = 5;    // simulator steps: 40 Hz
    static constexpr int kGnssEvery = 20;    // 10 Hz

    void setSigma(int i, double s) { C_[i][i] = s * s; }

    void predict(const ImuReading& imu, const Vec3& thrust, double dt) {
        double turn[3], push[3], pushI[3];
        for (int j = 0; j < 3; ++j) {
            turn[j] = imu.dTheta[j] - gyroBias_[j] * dt;
            push[j] = imu.dV[j] - accBias_[j] * dt;
            x_[iW + j] = turn[j] / dt;
        }
        // state
        const double dq[4] = {1.0, 0.5 * turn[0], 0.5 * turn[1], 0.5 * turn[2]};
        double q[4], mid[4];
        quatMul(&x_[iQ], dq, q);
        quatNormalize(q);
        quatSlerp(&x_[iQ], q, 0.5, mid);
        quatRotate(mid, push, pushI);
        for (int j = 0; j < 3; ++j) {
            const double v = x_[iV + j] + pushI[j] + rocket_.g[j] * dt;
            x_[iR + j] += 0.5 * (x_[iV + j] + v) * dt;
            x_[iV + j] = v;
        }
        std::copy(q, q + 4, x_.begin() + iQ);
        const double mag = std::sqrt(thrust[0] * thrust[0] + thrust[1] * thrust[1] + thrust[2] * thrust[2]);
        x_[iM] -= rocket_.alpha() * mag * dt;    // mass is not measured, it follows from the commanded thrust

        // covariance: C = F C F^T + Q. F is the identity plus three effects:
        //   a velocity error moves the position, a tilt error points the thrust the wrong way,
        //   a bias adds up over time.
        Mat3 R;
        for (int k = 0; k < 3; ++k) {
            const double axis[3] = {k == 0 ? 1.0 : 0.0, k == 1 ? 1.0 : 0.0, k == 2 ? 1.0 : 0.0};
            double col[3];
            quatRotate(mid, axis, col);
            for (int j = 0; j < 3; ++j) R[j][k] = col[j];
        }
        const Mat3 tilt = {{{0, pushI[2], -pushI[1]}, {-pushI[2], 0, pushI[0]}, {pushI[1], -pushI[0], 0}}};
        for (bool rows : {true, false}) {
            auto at = [&](int i, int c) -> double& { return rows ? C_[i][c] : C_[c][i]; };
            for (int c = 0; c < N; ++c) {
                for (int j = 0; j < 3; ++j) at(P + j, c) += dt * at(V + j, c);
                for (int j = 0; j < 3; ++j)
                    for (int k = 0; k < 3; ++k) at(V + j, c) += tilt[j][k] * at(A + k, c) - dt * R[j][k] * at(BA + k, c);
                for (int j = 0; j < 3; ++j)
                    for (int k = 0; k < 3; ++k) at(A + j, c) -= dt * R[j][k] * at(BG + k, c);
            }
        }
        const double qa = e_.gyroNoise * e_.gyroNoise * dt + std::pow(e_.gyroVibration * dt, 2);
        const double qv = e_.accNoise * e_.accNoise * dt + std::pow(e_.accVibration * dt, 2);
        for (int j = 0; j < 3; ++j) { C_[A + j][A + j] += qa; C_[V + j][V + j] += qv; }
    }

    void correct(const State& truth) {
        if (!aided_) return;
        if (count_ % kGnssEvery == 0) {
            for (int j = 0; j < 3; ++j)
                update(P + j, OG + j, sensors_.gnssPosition(truth, j) - x_[iR + j] - gnssOffset_[j], e_.gnssNoise);
            for (int j = 0; j < 3; ++j)
                update(V + j, -1, sensors_.gnssVelocity(truth, j) - x_[iV + j], e_.gnssVelNoise);
        }
        double height;
        if (count_ % kRadarEvery == 0 && sensors_.radar(truth, height))
            update(P + 2, OR, height - x_[iR + 2] - radarOffset_, e_.radarSigma(height));
    }

    // One reading of error i (plus the sensor's own offset, if it has one).
    // innovation = measured minus expected.
    void update(int i, int offset, double innovation, double sigma) {
        std::array<double, N> CH;                                     // C H^T
        for (int r = 0; r < N; ++r) CH[r] = C_[r][i] + (offset >= 0 ? C_[r][offset] : 0.0);
        const double S = CH[i] + (offset >= 0 ? CH[offset] : 0.0) + sigma * sigma;
        std::array<double, N> d;                                      // correction = gain * innovation
        for (int r = 0; r < N; ++r) d[r] = CH[r] / S * innovation;
        for (int r = 0; r < N; ++r)
            for (int c = 0; c < N; ++c) C_[r][c] -= CH[r] * CH[c] / S;

        for (int j = 0; j < 3; ++j) {
            x_[iR + j] += d[P + j];
            x_[iV + j] += d[V + j];
            gyroBias_[j] += d[BG + j];
            accBias_[j] += d[BA + j];
            gnssOffset_[j] += d[OG + j];
        }
        radarOffset_ += d[OR];
        rotateInertial(&d[A]);
    }

    void rotateInertial(const double* a) {
        const double dq[4] = {1.0, 0.5 * a[0], 0.5 * a[1], 0.5 * a[2]};
        double q[4];
        quatMul(dq, &x_[iQ], q);
        quatNormalize(q);
        std::copy(q, q + 4, x_.begin() + iQ);
    }

    using Mat3 = std::array<std::array<double, 3>, 3>;

    RocketParams rocket_;
    SensorErrors e_;
    Sensors sensors_;
    bool aided_ = true;
    long count_ = 0;
    State x_{};                                        // the estimate
    Vec3 gyroBias_{}, accBias_{}, gnssOffset_{};       // estimated sensor errors
    double radarOffset_ = 0;
    std::array<std::array<double, N>, N> C_{};         // error covariance
};

}  // namespace pdg
