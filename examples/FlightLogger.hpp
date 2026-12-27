#pragma once

#include "pdg/rocket.hpp"
#include <fstream>

class FlightLogger {

private:

    std::ofstream file;
    double lastTime = -1.0;

public:

    explicit FlightLogger(const char* path) {

        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(path);
        file.precision(17);

        file << "t,m,rx,ry,rz,vx,vy,vz,"
                "q0,q1,q2,q3,wx,wy,wz,Tx,Ty,Tz\n";
    }

    void record(double t,
                const pdg::State& x,
                const pdg::Vec3& u) {

        if (t == lastTime) return;

        file << t;

        for (double v : x)
            file << ',' << v;

        for (double v : u)
            file << ',' << v;

        file << '\n';

        lastTime = t;
    }

    void close() {
        file.close();
    }
};