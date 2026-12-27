// C interface between the pdg simulator and the Python training code.
//
//   env_*      many rockets stepped together (used for DAgger, PPO and evaluation)
//   teacher_*  SCvx + PD teacher: flies demonstrations, or labels the
//              states that the student visited
//   baseline   the classical controllers, on exactly the same rockets
//
// Every rocket is fully defined by (seed, id, level): the same triple gives the
// same initial state and the same plant errors for every controller.
#include "../examples/DatasetGenerator.hpp"
#include "pdg/navigation.hpp"
#include "pdg/wind.hpp"

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

using namespace pdg;

namespace {
constexpr double kDt = 0.005;       // simulator step [s]
constexpr double kPi = 3.14159265358979323846;
constexpr int kStats = 10;

double gGimbal = 12.0 * kPi / 180.0;   // hard nozzle limit, same for every controller
double gStartTilt = 2.0;               // largest starting tilt [deg]
double gStartHeight = 500.0;            // mean height at the start [m]
double gStartDescent = 50.0;            // mean descent speed at the start [m/s]
double gHeightLow = 0, gHeightHigh = 0;   // training range of the start height [m], 0: off
double gSidePos = 0, gSideVel = 0;        // with that range: extra spread per horizontal axis [m], [m/s]
bool gAir = false;                      // drag, side force and wind
double gWind = 0.0;                    // steady wind, sigma per axis [m/s]
bool gAoaLimit = true;                 // planner limit of 35 deg between body and flight path
int gBaselineSensors = 0;              // 1: the classical controllers fly on the filter too

template <class F>
void parallelFor(int n, int threads, F f) {
    std::atomic<int> next{0};
    auto work = [&] { for (int i; (i = next++) < n;) f(i); };
    std::vector<std::thread> pool;
    for (int k = 1; k < std::min(threads, n); ++k) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
}

// Physical limits of the engine: thrust range and nozzle cone.
Vec3 limitCommand(const Vec3& u, const RocketParams& r) {
    const double lat = std::hypot(u[0], u[1]);
    const double mag = std::clamp(std::hypot(lat, u[2]), r.Tmin, r.Tmax);
    const double angle = std::min(std::atan2(lat, u[2]), gGimbal);
    const double s = lat > 1e-9 ? mag * std::sin(angle) / lat : 0.0;
    return {s * u[0], s * u[1], mag * std::cos(angle)};
}

struct Rocket {
    ScvxParams p;          // true vehicle (never tightened)
    PlantDispersions d;    // errors the controllers do not know about
    State x0{};
    AeroParams air;        // differs a little from rocket to rocket
    double height = 500;   // mean start height, scales the first guess of the flight time
};

// level 0: perfect plant. level 1: the 1-sigma values in McDispersions. 2: twice that.
Rocket makeRocket(std::uint64_t seed, int id, double level) {
    Rocket r;
    DatasetGenerator start(seed);
    start.maxTiltDeg = gStartTilt;
    r.p = start.sample(id);
    r.height = gStartHeight;
    double descent = gStartDescent;
    if (gHeightHigh > 0) {   // higher starts may also be faster, up to the same braking per metre
        NormalSampler n(seed ^ 0x3C3C3C3CULL, id);
        r.height = gHeightLow + (gHeightHigh - gHeightLow) * n.uniform();
        const double fast = std::max(45.0, 50.0 * std::sqrt(r.height / 500.0));
        descent = 45.0 + (fast - 45.0) * n.uniform();
        for (int j = 0; j < 2; ++j) {
            r.p.r0[j] += gSidePos * (2.0 * n.uniform() - 1.0);
            r.p.v0[j] += gSideVel * (2.0 * n.uniform() - 1.0);
        }
    }
    r.p.r0[2] += r.height - 500.0;
    r.p.v0[2] -= descent - 50.0;
    if (!gAoaLimit) r.p.stcs.clear();
    r.x0[iM] = r.p.rocket.mWet;
    std::copy(r.p.r0.begin(), r.p.r0.end(), r.x0.begin() + iR);
    std::copy(r.p.v0.begin(), r.p.v0.end(), r.x0.begin() + iV);
    std::copy(r.p.q0.begin(), r.p.q0.end(), r.x0.begin() + iQ);
    if (level > 0) {
        NormalSampler n(seed ^ 0xA5A5A5A5ULL, id);
        const McDispersions s;
        r.d.thrustScale = 1 + level * s.thrustScaleSigma * n.normal();
        r.d.ispScale = 1 + level * s.ispScaleSigma * n.normal();
        r.d.thrustMisalignRad = level * s.misalignSigmaDeg * kPi / 180 * n.normal();
        r.d.misalignAzimuthRad = 2 * kPi * n.uniform();
        r.d.actuatorTau = level * s.actuatorTau;
    }
    if (gAir) {   // uncertain in practice, assumed spread
        NormalSampler n(seed ^ 0x5A5A5A5AULL, id);
        r.air.on = true;
        r.air.cdAxial *= std::max(0.0, 1 + 0.3 * n.normal());
        r.air.cdSide *= std::max(0.0, 1 + 0.15 * n.normal());
        r.air.centre += 1.0 * n.normal();
    }
    return r;
}

void writeStats(const TouchdownState& td, double* s) {
    s[0] = td.landed; s[1] = DatasetGenerator::passes(td); s[2] = td.time;
    s[3] = td.lateralError; s[4] = td.verticalSpeed; s[5] = td.lateralSpeed;
    s[6] = td.tiltDeg; s[7] = td.rateDegS; s[8] = td.propellantUsed; s[9] = 0;
}

// Set the wind for the next simulator step.
void blow(RocketSim& sim, Wind& wind, const State& x) {
    if (!gAir) return;
    const Vec3& w = wind.now();
    const double airspeed = std::hypot(x[iV] - w[0], x[iV + 1] - w[1], x[iV + 2] - w[2]);
    sim.setWind(wind.at(x[iR + 2], airspeed, kDt));
}

// ---------------------------------------------------------------------------
struct Env {
    Rocket r;
    RocketSim sim{RocketParams{}};
    State x{};
    Navigation nav{RocketParams{}, SensorErrors{}, 0, 0};
    Wind wind{0, 0, 0};
    Vec3 uAct{};
    double t = 0;
    bool started = false, done = true;
};

struct EnvBatch {
    std::vector<Env> e;
    int threads;
    int sensors = 0;          // 0: off, 1: IMU + GNSS + radar, 2: IMU alone
    SensorErrors errors;
};

// ---------------------------------------------------------------------------
// The teacher plans with a thrust margin and replans from the state it is shown.
class Teacher {
public:
    Teacher(const Rocket& r, double margin, double period)
        : real_(r.p.rocket), plan_(r.p), period_(period) {
        plan_.rocket.Tmax *= 1 - margin;
        plan_.tfMin = 1.0;
        for (double guess : {13.0, 15.0, 11.0}) {
            plan_.tfGuess = guess * std::sqrt(r.height / 500.0);
            if (ScvxPlanner(plan_).solve(active_)) { ok_ = true; break; }
        }
        next_ = period_;
        plan_.maxIters = 40;   // a replan that has not converged by now rarely does
    }
    bool ok() const { return ok_; }

    // Returns false when the active plan is too old to be a trustworthy label.
    bool command(double t, const State& x, Vec3& u) {
        const double left = active_.tf - (t - start_);
        if (period_ > 0 && t + 1e-9 >= next_ && left >= plan_.tfMin) {
            ScvxSolution s;
            if (ScvxPlanner(Replanner(plan_).at(x, left)).solve(s, &active_, t - start_)) {
                active_ = s;
                start_ = t;
                next_ = t + period_;
                stale_ = false;
            } else {
                next_ = t + 0.5 * period_;
                stale_ = t - start_ > 2.0 * period_;
            }
        }
        u = limitCommand(TrajectoryTracker(real_, active_).command(t - start_, x), real_);
        return !stale_;
    }

private:
    RocketParams real_;
    ScvxParams plan_;
    ScvxSolution active_;
    double period_, start_ = 0, next_ = 0;
    bool ok_ = false, stale_ = false;
};
}  // namespace

extern "C" {

void set_gimbal(double deg) { gGimbal = deg * kPi / 180.0; }
// wind: sigma of the steady wind per axis, 4 m/s is ordinary weather
void set_air(int on, double wind) { gAir = on != 0; gWind = wind; }
void set_aoa_limit(int on) { gAoaLimit = on != 0; }
void set_start_tilt(double deg) { gStartTilt = deg; }
void set_start_height(double height, double descent) { gStartHeight = height; gStartDescent = descent; }
void set_start_range(double low, double high, double sidePos, double sideVel) {
    gHeightLow = low;
    gHeightHigh = high;
    gSidePos = sidePos;
    gSideVel = sideVel;
}
void set_baseline_sensors(int on) { gBaselineSensors = on; }

EnvBatch* env_create(int n, int threads) { return new EnvBatch{std::vector<Env>(n), threads, 0, {}}; }
void env_free(EnvBatch* b) { delete b; }

// Call before env_reset. mode: see EnvBatch::sensors. scale: 1 = datasheet errors, 2 = twice as large.
void env_sensors(EnvBatch* b, int mode, double scale) {
    b->sensors = mode;
    b->errors = SensorErrors().times(scale);
}

// Start rockets ids[i]. x: n*14 states. plant: n*5 hidden parameters (critic only).
void env_reset(EnvBatch* b, std::uint64_t seed, const int* ids, const double* level,
               double* x, double* plant) {
    for (size_t i = 0; i < b->e.size(); ++i) {
        Env& e = b->e[i];
        e.r = makeRocket(seed, ids[i], level[i]);
        e.sim = RocketSim(e.r.p.rocket, e.r.d);
        e.sim.setAero(e.r.air);
        e.wind = Wind(gWind, seed + 54321, ids[i]);
        e.x = e.r.x0;
        e.t = 0;
        e.started = e.done = false;
        if (b->sensors) {
            e.nav = Navigation(e.r.p.rocket, b->errors, seed + 12345, ids[i]);
            e.nav.start(e.x, b->sensors == 1);
        }
        std::copy(e.x.begin(), e.x.end(), x + 14 * i);
        const auto& d = e.r.d;
        const double h[5] = {d.thrustScale, d.ispScale,
                             d.thrustMisalignRad * std::cos(d.misalignAzimuthRad),
                             d.thrustMisalignRad * std::sin(d.misalignAzimuthRad), d.actuatorTau};
        std::copy(h, h + 5, plant + 5 * i);
    }
}

// Hold body thrust u (n*3, N) for `hold` simulator steps. done becomes 1 on the step
// that ends the flight, and only then stats (n*10) is written.
void env_step(EnvBatch* b, const double* u, int hold, double tMax, double* x,
              unsigned char* done, double* stats) {
    parallelFor(static_cast<int>(b->e.size()), b->threads, [&](int i) {
        Env& e = b->e[i];
        done[i] = 0;
        if (e.done) return;
        const Vec3 cmd = limitCommand({u[3 * i], u[3 * i + 1], u[3 * i + 2]}, e.r.p.rocket);
        if (!e.started) {
            e.uAct = e.sim.settledThrust(cmd);   // same start as RocketSim::fly
            e.started = true;
        }
        for (int k = 0; k < hold && !e.done; ++k) {
            const State prev = e.x;
            blow(e.sim, e.wind, e.x);
            e.sim.step(e.x, cmd, cmd, cmd, e.uAct, kDt);
            e.t += kDt;
            if (b->sensors) e.nav.step(prev, e.x, cmd, kDt);
            const bool landed = e.x[iR + 2] <= 0.0;
            if (landed || e.t >= tMax - 1e-9) {
                e.done = true;
                done[i] = 1;
                writeStats(finalizeTouchdown(e.x, prev, e.t, kDt, e.r.x0[iM], landed),
                           stats + kStats * i);
            }
        }
        std::copy(e.x.begin(), e.x.end(), x + 14 * i);
    });
}

// State estimate of the filter. y: n*14.
void env_estimate(EnvBatch* b, double* y) {
    for (size_t i = 0; i < b->e.size(); ++i) {
        const State& s = b->e[i].nav.estimate();
        std::copy(s.begin(), s.end(), y + 14 * i);
    }
}

// Filter check. error, sigma: n*12, see Navigation::check.
void env_nav_check(EnvBatch* b, double* error, double* sigma) {
    for (size_t i = 0; i < b->e.size(); ++i)
        b->e[i].nav.check(b->e[i].x, error + 12 * i, sigma + 12 * i);
}

// Label logged student flights. x: n*T*14, len[i] valid rows, one row per `hold` simulator steps.
// u: n*T*3 teacher commands, ok: n*T, 0 where there is no trustworthy label.
void teacher_label(int n, int T, std::uint64_t seed, const int* ids, const double* level,
                   const int* len, const double* x, int hold, double margin, double period,
                   int threads, double* u, unsigned char* ok) {
    parallelFor(n, threads, [&](int i) {
        std::fill(ok + i * T, ok + (i + 1) * T, 0);
        Teacher teacher(makeRocket(seed, ids[i], level[i]), margin, period);
        if (!teacher.ok()) return;
        double t = 0;   // summed like the simulator clock, so labels repeat exactly
        for (int k = 0; k < len[i]; ++k) {
            State s;
            std::copy_n(x + 14 * (i * T + k), 14, s.begin());
            Vec3 c;
            ok[i * T + k] = teacher.command(t, s, c);
            std::copy(c.begin(), c.end(), u + 3 * (i * T + k));
            for (int j = 0; j < hold; ++j) t += kDt;
        }
    });
}

// Classical controllers. period <= 0: one plan then PD. hold: control period in
// simulator steps (1 = 200 Hz). noise: fraction of thrust added to the flown command
// (clean label is logged). Logging pointers may be null.
void baseline(int n, int T, std::uint64_t seed, const int* ids, const double* level,
              double margin, double period, int hold, double noise, double tMax, int threads,
              double* stats, double* x, double* u, int* len) {
    parallelFor(n, threads, [&](int i) {
        std::fill(stats + kStats * i, stats + kStats * (i + 1), 0.0);
        if (len) len[i] = 0;
        const Rocket r = makeRocket(seed, ids[i], level[i]);
        Teacher teacher(r, margin, period);
        if (!teacher.ok()) return;
        NormalSampler rng(seed + 99991, ids[i]);
        RocketSim sim(r.p.rocket, r.d);
        sim.setAero(r.air);
        Wind wind(gWind, seed + 54321, ids[i]);
        Vec3 held{}, push{};
        int calls = 0;
        Navigation nav(r.p.rocket, SensorErrors{}, seed + 12345, ids[i]);   // same sensors as env_reset
        if (gBaselineSensors) nav.start(r.x0);
        State before = r.x0;
        const auto td = sim.fly(r.x0, [&](double t, const State& truth) {
            const int k = std::max(0, calls++ - 1);   // fly() asks for t = 0 twice
            if (gBaselineSensors && k > 0) nav.step(before, truth, held, kDt);
            before = truth;
            if (calls > 1) blow(sim, wind, truth);
            const State& s = gBaselineSensors ? nav.estimate() : truth;
            if (k % hold == 0 && !(calls == 2)) {
                Vec3 c;
                teacher.command(t, s, c);
                const int row = k / hold;
                if (x && row < T) {
                    std::copy(s.begin(), s.end(), x + 14 * (i * T + row));
                    std::copy(c.begin(), c.end(), u + 3 * (i * T + row));
                    len[i] = row + 1;
                }
                for (int j = 0; j < 3; ++j) {   // slowly varying push, so states really move
                    push[j] = 0.9 * push[j] + std::sqrt(1 - 0.81) * rng.normal();
                    c[j] += noise * r.p.rocket.Tmax * push[j];
                }
                held = limitCommand(c, r.p.rocket);
            }
            return held;
        }, kDt, tMax);
        writeStats(td, stats + kStats * i);
        stats[kStats * i + 9] = 1;   // a plan was found
    });
}

// Plain C++ forward pass of the policy MLP, one thread, no libraries. w holds each
// layer as weights (out*in) then bias. Returns microseconds per call; y is the output.
double policy_run(const float* w, const int* dims, int layers, const float* x, float* y, int repeat) {
    std::vector<float> a, b;
    const auto start = std::chrono::steady_clock::now();
    for (int n = 0; n < repeat; ++n) {
        a.assign(x, x + dims[0]);
        const float* p = w;
        for (int l = 0; l < layers; ++l) {
            const int in = dims[l], out = dims[l + 1];
            b.assign(out, 0.0f);
            for (int i = 0; i < out; ++i, p += in) {
                float s = 0;
                for (int j = 0; j < in; ++j) s += p[j] * a[j];
                b[i] = s;
            }
            for (int i = 0; i < out; ++i) {
                b[i] += *p++;
                if (l + 1 < layers) b[i] /= 1.0f + std::exp(-b[i]);   // SiLU
            }
            a.swap(b);
        }
        std::copy(a.begin(), a.end(), y);
    }
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / repeat;
}

// Mean time of one cold SCvx solve and one warm replan on a single thread [ms].
void solver_timing(int n, std::uint64_t seed, double* coldMs, double* warmMs) {
    using clock = std::chrono::steady_clock;
    auto ms = [](clock::time_point a) {
        return std::chrono::duration<double, std::milli>(clock::now() - a).count();
    };
    double cold = 0, warm = 0;
    int nc = 0, nw = 0;
    for (int i = 0; i < n; ++i) {
        Rocket r = makeRocket(seed, i, 0);
        r.p.rocket.Tmax *= 0.9;
        r.p.tfGuess = 13;
        ScvxSolution s, w;
        auto a = clock::now();
        const bool ok = ScvxPlanner(r.p).solve(s);
        cold += ms(a);
        ++nc;
        if (!ok) continue;
        const int k = 4;   // replan from a node about 2.7 s into the plan
        a = clock::now();
        ScvxPlanner(Replanner(r.p).at(s.x[k], s.tf - s.t[k])).solve(w, &s, s.t[k]);
        warm += ms(a);
        ++nw;
    }
    *coldMs = cold / nc;
    *warmMs = warm / std::max(1, nw);
}
}
