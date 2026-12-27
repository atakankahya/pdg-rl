//
// Created by Atakan Kahya on 25.12.2026.
//

#include "FlightLogger.hpp"
#include "MpcController.hpp"
#include <algorithm>
#include <cstdio>


int main() {

    pdg::ScvxParams P;

    P.stcs.push_back(pdg::makeSpeedTriggeredAoA(40.0,35.0));

    pdg::ScvxParams planP = P;
    planP.rocket.Tmax *= 0.90;

    pdg::ScvxSolution firstPlan;

    if (!pdg::ScvxPlanner(planP).solve(firstPlan)) {
        std::puts("Initial plan fail");
        return 1;
    }

    pdg::State x0{};

    x0[pdg::iM] = P.rocket.mWet;

    std::copy(P.r0.begin(), P.r0.end(), x0.begin() + pdg::iR);
    std::copy(P.v0.begin(), P.v0.end(), x0.begin() + pdg::iV);
    std::copy(P.q0.begin(), P.q0.end(), x0.begin() + pdg::iQ);
    std::copy(P.w0.begin(), P.w0.end(), x0.begin() + pdg::iW);

    pdg::RocketSim sim(P.rocket);

    MpcController mpc(planP, firstPlan, P.rocket);

    FlightLogger logger("mpc_flight.csv");

    auto td = sim.fly(x0, [&mpc, &logger](double t,
                                       const pdg::State& x) {

    auto u = mpc.command(t, x);

    logger.record(t, x, u);

    return u;

}, 0.005);
    logger.close();



    if (!td.landed) {
        std::puts("Not touchdown");
        return 2;
    }

    std::printf("Time %.2f s | Fuel %.2f kg\n", td.time, td.propellantUsed);

    std::printf("Error %.2f m | Descent %.2f m/s | Tilt %.2f deg\n",
                td.lateralError,
                td.verticalSpeed,
                td.tiltDeg);
    return 0;


}
