//
// Created by Atakan Kahya on 25.12.2026.
//

#ifndef PDG_MPCCONTROLLER_HPP
#define PDG_MPCCONTROLLER_HPP

#include "Replanner.hpp"
#include "pdg/sim.hpp"

class MpcController {
private:

    pdg::ScvxParams params;
    pdg::RocketParams realRocket;
    pdg::ScvxSolution activePlan;

    Replanner replanner;

    double planStart = 0.0;
    double nextUpdate = 2.0;
    double updatePeriod = 2.0;

    // Read-only diagnostics for each flight. The initial solve is separate.
    int attempts = 0;
    int accepted = 0;

public:
    MpcController(const pdg::ScvxParams& p, const pdg::ScvxSolution& initialPlan, const pdg::RocketParams& real)
        : params(p), realRocket(real), activePlan(initialPlan), replanner(p) {};

    int replanAttempts() const { return attempts; }
    int replanSuccesses() const { return accepted; }

    pdg::Vec3 command(double t, const pdg::State& x) {

        if (nextUpdate <= 8.0 && t + 1e-9 >= nextUpdate) {

            double elapsed = t - planStart;
            double remaining = activePlan.tf - elapsed;

            nextUpdate += updatePeriod;

            if (remaining >= params.tfMin) {

                auto p = replanner.at(x, remaining);

                pdg::ScvxSolution candidate;

                ++attempts;
                if (pdg::ScvxPlanner(p).solve(candidate, &activePlan, elapsed)) {
                    ++accepted;
                    activePlan = candidate;
                    planStart = t;

                }
            }
        }

        pdg::TrajectoryTracker tracker(realRocket, activePlan);

        return tracker.command(t - planStart, x);
    }
};




#endif //PDG_MPCCONTROLLER_HPP
