// ex_dataset [new_directory] [number_of_flights] [seed] [workers]
#include "DatasetGenerator.hpp"
#include <charconv>
#include <future>
#include <iostream>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;

template<typename T>
T number(std::string_view s) {
    T value{};
    auto result = std::from_chars(s.data(), s.data() + s.size(), value);
    if (result.ec != std::errc{} || result.ptr != s.data() + s.size())
        throw std::invalid_argument("Expected an integer");
    return value;
}

int main(int argc, char** argv) try {
    const fs::path dir = argc > 1 ? argv[1] : "pdg_dataset";
    const int count = argc > 2 ? number<int>(argv[2]) : 100;
    const auto seed = argc > 3 ? number<std::uint64_t>(argv[3]) : 20261225ULL;
    const int workers = argc > 4 ? number<int>(argv[4]) : 4;
    if (argc > 5 || count < 1 || workers < 1 || workers > 64)
        throw std::invalid_argument("Usage: ex_dataset [new_dir] [count>=1] [seed] [workers=1..64]");
    if (!fs::create_directories(dir))
        throw std::runtime_error("Output already exists. Choose a new directory.");
    for (auto part : {"train", "validation", "test"}) fs::create_directory(dir / part);

    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(dir / "manifest.partial");
    out.precision(17);
    out << "id,split,seed,status,file,rows,over_gimbal_rows,max_gimbal_deg,initial_attempts,"
           "replans,accepted,td_s,xy_m,descent_mps,vxy_mps,tilt_deg,rate_deg_s,fuel_kg,"
           "m0,x0,y0,z0,vx0,vy0,vz0,q0,q1,q2,q3,wx0,wy0,wz0\n";
    const DatasetGenerator teacher(seed);
    int success = 0;
    std::int64_t rows = 0, violations = 0;
    // Independent flights run in parallel. Write the manifest in stable ID order.
    for (int base = 0; base < count;) {
        std::vector<std::future<DatasetGenerator::Flight>> batch;
        for (int j = 0; j < workers && base < count; ++j, ++base)
            batch.push_back(std::async(std::launch::async, [&, id = base] {
                return teacher.runFlight(id, dir);
            }));
        for (auto& job : batch) {
            auto f = job.get();
            const auto& td = f.td;
            out << f.id << ',' << teacher.split(f.id) << ',' << seed << ',' << f.status
                << ',' << f.file << ',' << f.rows << ',' << f.violations << ',';
            if (f.rows) out << f.maxGimbal;
            out << ',' << f.plans << ',' << f.attempts << ',' << f.accepted << ',';
            if (td.landed) {
                out << td.time << ',' << td.lateralError << ',' << td.verticalSpeed << ','
                    << td.lateralSpeed << ',' << td.tiltDeg << ',' << td.rateDegS << ','
                    << td.propellantUsed;
            } else out << ",,,,,,";
            for (double v : f.initial) out << ',' << v;
            out << std::endl;
            success += f.status == "success";
            rows += f.rows;
            violations += f.violations;
        }
        std::cout << base << "/" << count << " cases, " << success << " passed, "
                  << rows << " samples, " << violations << " over gimbal" << std::endl;
    }
    out.close();
    fs::rename(dir / "manifest.partial", dir / "manifest.csv");
    return success ? 0 : 2;
} catch (const std::exception& e) {
    std::cerr << "ex_dataset: " << e.what() << '\n';
    return 1;
}
