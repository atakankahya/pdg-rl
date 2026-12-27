// Wind along one flight: a steady wind that gets weaker close to the ground, plus gusts.
// Gusts follow the low-altitude Dryden model of MIL-F-8785C (first-order filters on all axes).
#pragma once

#include <algorithm>
#include <cmath>

#include "pdg/mc.hpp"

namespace pdg {

class Wind {
public:
    // sigma: size of the steady wind per horizontal axis, 6 m above the ground [m/s].
    // 4 m/s gives 5 m/s of wind on average and 10 m/s in 5% of the cases.
    Wind(double sigma, std::uint64_t seed, int id) : rng_(seed, id) {
        steady_ = {sigma * rng_.normal(), sigma * rng_.normal(), 0.0};
        speed_ = std::hypot(steady_[0], steady_[1]);
    }

    // Wind at height z, dt after the last call. airspeed: speed of the rocket relative to the air.
    Vec3 at(double z, double airspeed, double dt) {
        const double h = std::clamp(z, 3.0, 300.0);
        const double profile = std::pow(h / 6.0, 0.14);
        const double ft = h / 0.3048, shape = 0.177 + 0.000823 * ft;
        const double sigmaUp = 0.1 * speed_, sigmaSide = sigmaUp / std::pow(shape, 0.4);
        const double lengthSide = h / std::pow(shape, 1.2), lengthUp = h;
        for (int j = 0; j < 3; ++j) {
            const double sigma = j < 2 ? sigmaSide : sigmaUp, length = j < 2 ? lengthSide : lengthUp;
            const double keep = first_ ? 0.0 : std::exp(-std::max(airspeed, 1.0) * dt / length);
            gust_[j] = keep * gust_[j] + std::sqrt(1 - keep * keep) * rng_.normal();   // variance 1
            now_[j] = steady_[j] * profile + sigma * gust_[j];
        }
        first_ = false;
        return now_;
    }

    const Vec3& now() const { return now_; }

private:
    NormalSampler rng_;
    Vec3 steady_{}, gust_{}, now_{};
    double speed_ = 0;
    bool first_ = true;
};

}  // namespace pdg
