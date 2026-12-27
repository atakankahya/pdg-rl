#include "pdg/navigation.hpp"
#include "pdg/wind.hpp"
#include "test_framework.hpp"

using namespace pdg;

namespace {
State falling(double vx, double vz, double tiltRad = 0.0) {
    State x{};
    x[iM] = 15000;
    x[iR + 2] = 400;
    x[iV] = vx;
    x[iV + 2] = vz;
    x[iQ] = std::cos(tiltRad / 2);
    x[iQ + 2] = std::sin(tiltRad / 2);   // nose leans toward +x
    return x;
}
AeroParams air() { AeroParams a; a.on = true; return a; }
}  // namespace

TEST(drag_matches_hand_calculation) {
    double f[3], t[3];
    const State x = falling(0, -50);
    airForces(air(), x.data(), {0, 0, 0}, f, t);
    const double q = 0.5 * 1.225 * std::exp(-400.0 / 8500.0) * 2500;
    CHECK_NEAR(f[2], q * 0.6 * 3.14159265 * 2.25, 1.0);   // upward, against the fall
    CHECK_NEAR(f[0], 0.0, 1e-9);
    CHECK_NEAR(t[1], 0.0, 1e-9);
}

TEST(no_force_when_moving_with_the_air) {
    double f[3], t[3];
    airForces(air(), falling(7, 0).data(), {7, 0, 0}, f, t);
    for (int j = 0; j < 3; ++j) { CHECK_NEAR(f[j], 0.0, 1e-9); CHECK_NEAR(t[j], 0.0, 1e-9); }
}

TEST(wind_pushes_downwind) {
    double f[3], t[3];
    airForces(air(), falling(0, 0).data(), {10, 0, 0}, f, t);
    CHECK_NEAR(f[0], 0.5 * 1.225 * std::exp(-400.0 / 8500.0) * 100 * 0.75 * 75, 1.0);
}

TEST(falling_tail_first_is_stable) {
    // Falling straight down with the nose leaning to +x: the air must turn the nose back (about -y).
    double f[3], t[3];
    airForces(air(), falling(0, -50, 0.1).data(), {0, 0, 0}, f, t);
    CHECK(t[1] < 0);
}

TEST(air_off_changes_nothing_and_drag_takes_energy) {
    RocketParams p;
    RocketSim plain(p), off(p), on(p);
    off.setAero(AeroParams{});
    off.setWind({20, 0, 0});
    on.setAero(air());
    State a = falling(-20, -50), b = a, c = a;
    Vec3 ua{0, 0, 1.5e5}, ub = ua, uc = ua;
    for (int k = 0; k < 400; ++k) {
        plain.step(a, {0, 0, 1.5e5}, {0, 0, 1.5e5}, {0, 0, 1.5e5}, ua, 0.005);
        off.step(b, {0, 0, 1.5e5}, {0, 0, 1.5e5}, {0, 0, 1.5e5}, ub, 0.005);
        on.step(c, {0, 0, 1.5e5}, {0, 0, 1.5e5}, {0, 0, 1.5e5}, uc, 0.005);
    }
    for (int j = 0; j < kNx; ++j) CHECK(a[j] == b[j]);
    CHECK(c[iV + 2] > a[iV + 2]);              // falls slower
    CHECK(std::fabs(c[iV]) < std::fabs(a[iV])); // and drifts slower
}

TEST(gusts_have_the_dryden_size) {
    // Many flights at 100 m: spread of the gusts around the steady wind.
    double up = 0, side = 0, speed2 = 0;
    const int n = 20000;
    for (int i = 0; i < n; ++i) {
        Wind w(4.0, 5, i);
        Vec3 v{};
        for (int k = 0; k < 5; ++k) v = w.at(100, 60, 0.005);
        up += v[2] * v[2];
        speed2 += v[0] * v[0] + v[1] * v[1];
    }
    // E|steady|^2 = 2 * 4^2, vertical sigma = 0.1 * speed
    CHECK_NEAR(up / n, 0.01 * 32, 0.02);
    const double shape = 0.177 + 0.000823 * 100 / 0.3048, gust = 0.01 * 32 / std::pow(shape, 0.8);
    side = speed2 / n;
    CHECK_NEAR(side, 32 * std::pow(100 / 6.0, 0.28) + 2 * gust, 2.0);
}

int main() { return pdgtest::runAll(); }
