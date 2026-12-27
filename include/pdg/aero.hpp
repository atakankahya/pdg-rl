// Air forces on the falling rocket. Only the simulator models them. The planner and
// the agent have no knowledge of them, nor of the engine errors.
//
// The rocket falls tail first. Two forces act at the centre of pressure:
//   axial force  along the body      (Cd * base area)
//   side force   across the body     (Cd * side area), large when the rocket flies at an angle
// Assumed: subsonic flow, air force independent of the engine plume except for the low axial Cd.
#pragma once

#include <cmath>

#include "pdg/rocket.hpp"

namespace pdg {

struct AeroParams {
    bool on = false;
    double diameter = 3.0;       // m, assumed
    double length = 25.0;        // m, fits the inertia of RocketParams (m L^2 / 12)
    double cdAxial = 0.6;        // assumed, low because the running engine shields the base
    double cdSide = 0.75;        // cylinder of finite length in cross flow, assumed
    double centre = 0.65;        // m, centre of pressure above the centre of mass (middle of the body)
    double rho0 = 1.225;         // kg/m^3 at the ground
    double scaleHeight = 8500.0; // m
};

// Air force (inertial) and torque (body) for the wind `wind` (inertial, the direction the air moves).
inline void airForces(const AeroParams& a, const double* x, const Vec3& wind, double* force, double* torque) {
    const double pi = 3.14159265358979323846;
    const double back[4] = {x[iQ], -x[iQ + 1], -x[iQ + 2], -x[iQ + 3]};
    const double rel[3] = {x[iV] - wind[0], x[iV + 1] - wind[1], x[iV + 2] - wind[2]};
    double v[3];
    quatRotate(back, rel, v);                                   // speed through the air, body axes
    const double half = 0.5 * a.rho0 * std::exp(-x[iR + 2] / a.scaleHeight);
    const double side = std::hypot(v[0], v[1]);
    const double kSide = half * a.cdSide * a.diameter * a.length * side;
    const double kAxial = half * a.cdAxial * pi / 4 * a.diameter * a.diameter * std::fabs(v[2]);
    const double f[3] = {-kSide * v[0], -kSide * v[1], -kAxial * v[2]};
    quatRotate(x + iQ, f, force);
    torque[0] = -a.centre * f[1];                               // (0, 0, centre) x f
    torque[1] = a.centre * f[0];
    torque[2] = 0.0;
}

}  // namespace pdg
