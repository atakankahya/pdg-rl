// Sensor models: IMU (gyro + accelerometer), GNSS and radar altimeter.
// navigation.hpp turns these readings into a state estimate.
//
// Three kinds of error:
//   bias, offset, scale: drawn once per flight, they stay the same
//   noise:               new at every reading
//   vibration:           engine vibration on the IMU, treated as extra noise
#pragma once

#include <algorithm>
#include <cmath>

#include "pdg/mc.hpp"

namespace pdg {

// 1-sigma values. The datasheets do not state whether their limits are 1-sigma, this is assumed.
struct SensorErrors {
    // IMU: Safran STIM318 datasheet TS1657 rev.11, 10 g accelerometer
    double gyroBias = 10.0 / 3600 * kDeg;      // rad/s, 4 deg/h run to run and 9 deg/h over temperature
    double gyroNoise = 0.15 / 60 * kDeg;       // rad/sqrt(s), 0.15 deg/sqrt(h)
    double gyroScale = 500e-6;
    double accBias = 1.5e-3 * 9.80665;         // m/s^2, 1.5 mg
    double accNoise = 0.015 / 60;              // m/s/sqrt(s), 0.015 m/s/sqrt(h)
    double accScale = 600e-6;
    double misalign = 1e-3;                    // rad, mounting error of the IMU
    double gyroVibration = 0.2 * kDeg;         // rad/s rms at 200 Hz, assumed
    double accVibration = 0.5;                 // m/s^2 rms at 200 Hz, assumed
    // GNSS, assumed: standard receiver without a base station
    double gnssOffset = 1.0;                   // m per horizontal axis
    double gnssOffsetUp = 1.5;                 // m, vertical
    double gnssNoise = 0.3;                    // m
    double gnssVelNoise = 0.05;                // m/s
    // Radar altimeter: Ainstein LR-D1 Pro. The split into offset and noise is assumed.
    double radarOffset = 0.075;                // m
    double radarNoise = 0.075;                 // m, below 5 m
    double radarNoiseHigh = 0.365;             // m, above 5 m
    double radarMin = 0.3, radarMax = 500.0;   // m, no reading outside
    // Initial uncertainty of the filter, assumed
    double startPos = 3.0, startVel = 0.2;     // m, m/s
    double startTilt = 0.3 * kDeg, startYaw = 1.0 * kDeg;

    static constexpr double kDeg = 3.14159265358979323846 / 180.0;

    // Every error k times larger. The radar's range stays the same.
    SensorErrors times(double k) const {
        SensorErrors s = *this;
        for (double* e : {&s.gyroBias, &s.gyroNoise, &s.gyroScale, &s.accBias, &s.accNoise, &s.accScale,
                          &s.misalign, &s.gyroVibration, &s.accVibration, &s.gnssOffset, &s.gnssOffsetUp,
                          &s.gnssNoise, &s.gnssVelNoise, &s.radarOffset, &s.radarNoise, &s.radarNoiseHigh,
                          &s.startPos, &s.startVel, &s.startTilt, &s.startYaw})
            *e *= k;
        return s;
    }
    double radarSigma(double z) const { return z < 5.0 ? radarNoise : radarNoiseHigh; }
};

struct ImuReading {
    Vec3 dTheta;   // rotation during dt, body axes [rad]
    Vec3 dV;       // velocity change without gravity, body axes [m/s]
};

class Sensors {
public:
    Sensors(const SensorErrors& e, std::uint64_t seed, int id) : e_(e), rng_(seed, id) {
        for (int j = 0; j < 3; ++j) {
            gyroBias_[j] = noise(e.gyroBias);
            accBias_[j] = noise(e.accBias);
            gyroScale_[j] = noise(e.gyroScale);
            accScale_[j] = noise(e.accScale);
            misalign_[j] = noise(e.misalign);
            gnssOffset_[j] = noise(j < 2 ? e.gnssOffset : e.gnssOffsetUp);
        }
        radarOffset_ = noise(e.radarOffset);
    }

    // True motion from x0 to x1 in, IMU reading out.
    ImuReading imu(const State& x0, const State& x1, const Vec3& g, double dt) {
        const double back[4] = {x0[iQ], -x0[iQ + 1], -x0[iQ + 2], -x0[iQ + 3]};
        double dq[4], mid[4];
        quatMul(back, &x1[iQ], dq);                      // small rotation, so angle = 2 * vector part
        quatSlerp(&x0[iQ], &x1[iQ], 0.5, mid);
        const double toBody[4] = {mid[0], -mid[1], -mid[2], -mid[3]};
        double dvI[3], w[3], a[3];
        for (int j = 0; j < 3; ++j) dvI[j] = x1[iV + j] - x0[iV + j] - g[j] * dt;   // an accelerometer does not measure gravity
        quatRotate(toBody, dvI, a);
        for (int j = 0; j < 3; ++j) w[j] = 2.0 * dq[j + 1] * (dq[0] < 0 ? -1.0 : 1.0);

        const double gyroSigma = std::hypot(e_.gyroNoise * std::sqrt(dt), e_.gyroVibration * dt);
        const double accSigma = std::hypot(e_.accNoise * std::sqrt(dt), e_.accVibration * dt);
        ImuReading r;
        for (int j = 0; j < 3; ++j) {
            const int k = (j + 1) % 3, l = (j + 2) % 3;
            const double wm = w[j] + misalign_[k] * w[l] - misalign_[l] * w[k];
            const double am = a[j] + misalign_[k] * a[l] - misalign_[l] * a[k];
            r.dTheta[j] = (1 + gyroScale_[j]) * wm + gyroBias_[j] * dt + noise(gyroSigma);
            r.dV[j] = (1 + accScale_[j]) * am + accBias_[j] * dt + noise(accSigma);
        }
        return r;
    }

    double gnssPosition(const State& x, int j) { return x[iR + j] + gnssOffset_[j] + noise(e_.gnssNoise); }
    double gnssVelocity(const State& x, int j) { return x[iV + j] + noise(e_.gnssVelNoise); }

    // Returns false when the ground is too close or too far to measure.
    // The beam is wide (43 x 30 deg), so a small tilt does not change the height it sees.
    bool radar(const State& x, double& height) {
        const double z = x[iR + 2];
        height = z + radarOffset_ + noise(e_.radarSigma(z));
        return z >= e_.radarMin && z <= e_.radarMax;
    }

    double noise(double sigma) { return sigma * rng_.normal(); }
    const Vec3& gyroBias() const { return gyroBias_; }   // only for checking the filter

private:
    SensorErrors e_;
    NormalSampler rng_;
    Vec3 gyroBias_{}, accBias_{}, gyroScale_{}, accScale_{}, misalign_{}, gnssOffset_{};
    double radarOffset_ = 0;
};

}  // namespace pdg
