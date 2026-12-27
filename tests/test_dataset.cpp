#include "../examples/DatasetGenerator.hpp"
#include "test_framework.hpp"

TEST(dataset_initial_conditions) {
    DatasetGenerator a(42), b(42), c(43);
    const pdg::ScvxParams nominal;
    CHECK(a.sample(1).r0 != c.sample(1).r0);
    CHECK(a.sample(1).r0 != a.sample(2).r0);
    int train = 0, validation = 0, test = 0;
    for (int id = 0; id < 100; ++id) {
        const auto p = a.sample(id);
        const auto q = b.sample(id);
        CHECK(p.r0 == q.r0 && p.v0 == q.v0 && p.q0 == q.q0);
        for (int j = 0; j < 3; ++j) {
            CHECK(std::abs(p.r0[j] - nominal.r0[j]) <= 20.0);
            CHECK(std::abs(p.v0[j] - nominal.v0[j]) <= 2.0);
        }
        double norm2 = 0;
        for (auto v : p.q0) norm2 += v * v;
        CHECK_NEAR(norm2, 1.0, 1e-12);
        CHECK(p.q0[0] >= std::cos(DatasetGenerator::rad));
        const std::string part = a.split(id);
        train += part == "train";
        validation += part == "validation";
        test += part == "test";
    }
    CHECK(train == 80 && validation == 10 && test == 10);
}

TEST(dataset_labels) {
    using D = DatasetGenerator;
    const double r = D::rad;
    CHECK_NEAR(D::gimbalDeg({0, 0, 100000}), 0, 1e-10);
    CHECK_NEAR(D::gimbalDeg({0, -std::sin(12*r), std::cos(12*r)}), 12, 1e-10);
    CHECK_NEAR(D::gimbalDeg({3, 4, 5}), 45, 1e-10);
    pdg::TouchdownState td;
    CHECK(!D::passes(td));
    td.landed = true;
    td.verticalSpeed = 4;
    CHECK(D::passes(td));
    td.lateralSpeed = 2.01;
    CHECK(!D::passes(td));
    td.lateralSpeed = 0;
    td.tiltDeg = 7.1;
    CHECK(!D::passes(td));
}

TEST_MAIN()
