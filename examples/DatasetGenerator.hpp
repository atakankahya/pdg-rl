#pragma once

#include "MpcController.hpp"
#include "pdg/mc.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

// One independently seeded, closed-loop flight per ID. Controls are never clipped here.
class DatasetGenerator {
public:
    static constexpr double dt = 0.005;
    static constexpr double rad = 3.14159265358979323846 / 180.0;

    struct Flight {
        int id = 0;
        pdg::State initial{};
        std::string status = "plan_failed";
        std::string file;
        int plans = 0, attempts = 0, accepted = 0, rows = 0, violations = 0;
        double maxGimbal = 0;
        pdg::TouchdownState td;
    };

    explicit DatasetGenerator(std::uint64_t seed) : seed_(seed) {}

    double maxTiltDeg = 2.0;   // largest starting tilt

    static const char* split(int id) {
        if (id % 10 == 9) return "test";
        if (id % 10 == 8) return "validation";
        return "train";
    }

    pdg::ScvxParams sample(int id) const {
        pdg::NormalSampler rng(seed_, id);
        auto offset = [&](double width) { return width * (2.0 * rng.uniform() - 1.0); };
        pdg::ScvxParams p;
        p.stcs.push_back(pdg::makeSpeedTriggeredAoA(40.0, 35.0));
        for (int j = 0; j < 3; ++j) {
            p.r0[j] += offset(20.0);  // m
            p.v0[j] += offset(2.0);   // m/s
        }
        // Rotate about a random horizontal axis. Body rates stay zero.
        const double half = 0.5 * maxTiltDeg * rng.uniform() * rad;  // half of the tilt angle
        const double az = rng.uniform() * 360.0 * rad;
        p.q0 = {std::cos(half), std::sin(half)*std::cos(az),
                std::sin(half)*std::sin(az), 0.0};
        return p;
    }

    static double gimbalDeg(const pdg::Vec3& u) {
        return std::atan2(std::hypot(u[0], u[1]), u[2]) / rad;
    }

    static bool passes(const pdg::TouchdownState& td) {
        const pdg::McConfig limits;
        return td.landed && td.lateralError <= limits.maxLateralError &&
               td.verticalSpeed <= limits.maxVerticalSpeed &&
               td.lateralSpeed <= limits.maxLateralSpeed && td.tiltDeg <= limits.maxTiltDeg;
    }

    Flight runFlight(int id, const std::filesystem::path& dir) const {
        Flight f;
        f.id = id;
        auto p = sample(id);
        f.initial = initialState(p);

        const pdg::RocketParams realRocket = p.rocket;
        p.rocket.Tmax *= 0.90;

        pdg::ScvxSolution first;
        for (double guess : {12.0, 14.0}) {
            ++f.plans;
            p.tfGuess = guess;
            if (pdg::ScvxPlanner(p).solve(first)) break;
        }
        if (!first.converged || !first.feasible) return f;

        MpcController teacher(p, first, realRocket);
        pdg::RocketSim sim(realRocket);
        f.file = std::string(split(id)) + "/flight_" + std::to_string(id) + ".csv";
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(dir / f.file);
        out.precision(17);
        out << "t,m,rx,ry,rz,vx,vy,vz,q0,q1,q2,q3,wx,wy,wz,Tx,Ty,Tz,"
               "gimbal_deg,over_gimbal,replan\n";

        double lastTime = -1;
        f.td = sim.fly(f.initial, [&](double t, const pdg::State& x) {
            const int previous = teacher.replanAttempts();
            const int accepted = teacher.replanSuccesses();
            auto u = teacher.command(t, x);
            // RocketSim requests t=0 twice, once to initialize the actuator.
            if (t == lastTime) return u;
            lastTime = t;
            for (double v : x) if (!std::isfinite(v)) throw std::runtime_error("Invalid state");
            for (double v : u) if (!std::isfinite(v)) throw std::runtime_error("Invalid action");
            const double angle = gimbalDeg(u);
            const bool over = angle > p.gimbalMaxDeg + 1e-8;
            const int update = teacher.replanAttempts() == previous ? 0 :
                               (teacher.replanSuccesses() > accepted ? 1 : -1);
            out << t;
            for (double v : x) out << ',' << v;
            for (double v : u) out << ',' << v;
            out << ',' << angle << ',' << over << ',' << update << '\n';
            ++f.rows;
            f.violations += over;
            f.maxGimbal = std::max(f.maxGimbal, angle);
            return u;
        }, dt, 60.0);
        out.close();
        f.attempts = teacher.replanAttempts();
        f.accepted = teacher.replanSuccesses();
        f.status = !f.td.landed ? "timeout" : passes(f.td) ? "success" : "miss";
        return f;
    }

private:
    std::uint64_t seed_;

    static pdg::State initialState(const pdg::ScvxParams& p) {
        pdg::State x{};
        x[pdg::iM] = p.rocket.mWet;
        std::copy(p.r0.begin(), p.r0.end(), x.begin() + pdg::iR);
        std::copy(p.v0.begin(), p.v0.end(), x.begin() + pdg::iV);
        std::copy(p.q0.begin(), p.q0.end(), x.begin() + pdg::iQ);
        std::copy(p.w0.begin(), p.w0.end(), x.begin() + pdg::iW);
        return x;
    }
};
