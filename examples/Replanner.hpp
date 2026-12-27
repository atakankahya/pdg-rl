//
// Created by Atakan Kahya on 25.12.2026.
//

#ifndef PDG_REPLANNER_HPP
#define PDG_REPLANNER_HPP

#include "pdg/scvx.hpp"
#include <algorithm>


class Replanner {
    pdg::ScvxParams base;

public:
    explicit Replanner(const pdg::ScvxParams& p) : base(p) {};

    pdg::ScvxParams at(const pdg::State& x, double timeLeft) const {
        auto p = base;
        p.verbose = false;
        p.tfGuess = timeLeft;

        p.rocket.mWet = x[pdg::iM];

        std::copy_n(x.begin() + pdg::iR, 3, p.r0.begin());
        std::copy_n(x.begin() + pdg::iV, 3, p.v0.begin());
        std::copy_n(x.begin() + pdg::iQ, 4, p.q0.begin());
        std::copy_n(x.begin() + pdg::iW, 3, p.w0.begin());

        return p;
    }
};





#endif //PDG_REPLANNER_HPP
