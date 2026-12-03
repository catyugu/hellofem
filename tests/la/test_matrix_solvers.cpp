// hellofem::la — Vector, MatrixCSR and iterative solver tests
// SPDX-License-Identifier: MIT

#include "la/KrylovSolver.h"
#include "la/LinearSolver.h"
#include "la/MatrixCSR.h"
#include "la/Vector.h"

#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "common/IndexMap.h"
#include "la/SparsityPattern.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

using namespace hellofem;

namespace {

    /// A shared index map for `n` scalar dofs.
    std::shared_ptr<common::IndexMap> imap(std::int32_t n)
    {
        return std::make_shared<common::IndexMap>(0, n);
    }

    /// Build a scalar MatrixCSR from a sparse entry list (row, col, value).
    la::MatrixCSR<double> make_matrix(std::int32_t n,
        const std::vector<std::tuple<std::int32_t, std::int32_t, double>>& triples)
    {
        la::SparsityPattern pattern(imap(n));
        for (auto [r, c, v] : triples)
            pattern.insert(r, c);
        pattern.finalize();

        la::MatrixCSR<double> A(pattern);
        for (std::int32_t r = 0; r < n; ++r) {
            std::vector<std::int32_t> row = {r};
            std::vector<std::int32_t> col_list;
            std::vector<double> val_list;
            for (auto [rr, cc, v] : triples)
                if (rr == r) {
                    col_list.push_back(cc);
                    val_list.push_back(v);
                }
            if (!col_list.empty())
                A.set(val_list, row, col_list);
        }
        return A;
    }

    /// 1D Poisson stiffness-like tridiagonal matrix: diag=2, off=-1.
    la::MatrixCSR<double> make_poisson(std::int32_t n)
    {
        la::SparsityPattern pattern(imap(n));
        for (std::int32_t i = 0; i < n; ++i) {
            pattern.insert(i, i);
            if (i > 0)
                pattern.insert(i, i - 1);
            if (i < n - 1)
                pattern.insert(i, i + 1);
        }
        pattern.finalize();

        la::MatrixCSR<double> A(pattern);
        std::vector<std::int32_t> row = {0};
        for (std::int32_t i = 0; i < n; ++i) {
            std::vector<std::int32_t> col;
            std::vector<double> val;
            if (i > 0) {
                col.push_back(i - 1);
                val.push_back(-1.0);
            }
            col.push_back(i);
            val.push_back(2.0);
            if (i < n - 1) {
                col.push_back(i + 1);
                val.push_back(-1.0);
            }
            A.set(val, row, col);
            row[0] = i + 1;
        }
        return A;
    }

} // namespace

TEST_CASE("Named LU refactorizes changed values and changed patterns", "[la]")
{
    auto A = make_matrix(3, {{0, 1, 2.0}, {1, 0, 3.0}, {1, 1, 4.0},
                                  {1, 2, 0.0}, {2, 2, 5.0}});
    la::LinearSettings settings;
    settings.solver_type = "superlu.lu";
    la::LinearSolver<double> solver;
    la::Vector<double> b(imap(3), 1);
    la::Vector<double> x(imap(3), 1);

    b.array() = {4.0, 11.0, 15.0};
    CHECK(solver.solve(A, x, b, false, settings) == 0);
    CHECK(x[0] == Catch::Approx(1.0));
    CHECK(x[1] == Catch::Approx(2.0));
    CHECK(x[2] == Catch::Approx(3.0));
    CHECK(b.array() == std::vector<double> {4.0, 11.0, 15.0});

    // A stored zero can become nonzero within one symbolic pattern.
    A.values()[3] = 1.0;
    CHECK(solver.solve(A, x, b, false, settings) == 0);
    CHECK(x[0] == Catch::Approx(0.0).margin(1e-14));

    // The count and order of values stay the same, but a column moves.
    const auto B = make_matrix(3, {{0, 2, 2.0}, {1, 0, 3.0}, {1, 1, 4.0},
                                      {1, 2, 1.0}, {2, 1, 5.0}});
    CHECK(solver.solve(B, x, b, false, settings) == 0);
    CHECK(x[0] == Catch::Approx(-1.0));
    CHECK(x[1] == Catch::Approx(3.0));
    CHECK(x[2] == Catch::Approx(2.0));

    settings.solver_type = "direct";
    CHECK_THROWS_AS(solver.solve(A, x, b, false, settings), std::runtime_error);
#ifndef HELLOFEM_WITH_PARDISO
    settings.solver_type = "mkl.lu";
    CHECK_THROWS_AS(solver.solve(A, x, b, false, settings), std::runtime_error);
#endif
}

TEST_CASE("Named LDLT methods factorize symmetric matrices and update their values", "[la]")
{
    const auto solved = [](std::string_view method) {
        auto A = make_matrix(2, {{0, 0, 4.0}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 1, 3.0}});
        la::LinearSettings settings;
        settings.solver_type = method;
        la::LinearSolver<double> solver;
        la::Vector<double> b(imap(2), 1);
        la::Vector<double> x(imap(2), 1);

        b.array() = {6.0, 7.0};
        CHECK(solver.solve(A, x, b, false, settings) == 0);
        CHECK(x[0] == Catch::Approx(1.0));
        CHECK(x[1] == Catch::Approx(2.0));

        A.values()[0] = 6.0;
        b.array() = {8.0, 7.0};
        CHECK(solver.solve(A, x, b, false, settings) == 0);
        CHECK(x[0] == Catch::Approx(1.0));
        CHECK(x[1] == Catch::Approx(2.0));
    };
    solved("eigen.ldlt");
#ifdef HELLOFEM_WITH_PARDISO
    solved("mkl.ldlt");
    solved("mkl.lu");
#endif
}

TEST_CASE("Matrices on one finalized pattern share the graph and own their values", "[la]")
{
    la::SparsityPattern pattern(imap(2));
    pattern.insert(0, 1);
    pattern.insert(1, 0);
    pattern.finalize();

    la::MatrixCSR<double> A(pattern);
    const la::MatrixCSR<double> B(pattern);
    CHECK(A.cols().data() == pattern.graph().first.data());
    CHECK(A.row_ptr().data() == B.row_ptr().data());
    A.values()[0] = 3.0;
    CHECK(B.values()[0] == 0.0);
}

TEST_CASE("Vector: set, array, norms and inner product", "[la]")
{
    auto map = imap(3);
    la::Vector<double> v(map, 1);
    v.set(0);
    REQUIRE(v.array().size() == 3);
    REQUIRE(v.bs() == 1);

    v.array()[0] = 1.0;
    v.array()[1] = 2.0;
    v.array()[2] = 3.0;

    REQUIRE(la::squared_norm(v) == Catch::Approx(14.0));
    REQUIRE(la::norm(v, la::Norm::l2) == Catch::Approx(std::sqrt(14.0)));
    REQUIRE(la::norm(v, la::Norm::l1) == Catch::Approx(6.0));
    REQUIRE(la::norm(v, la::Norm::linf) == Catch::Approx(3.0));

    la::Vector<double> w(map, 1);
    w.array()[0] = 2.0;
    w.array()[1] = 3.0;
    w.array()[2] = 4.0;
    REQUIRE(la::inner_product(v, w) == Catch::Approx(20.0));
}

TEST_CASE("MatrixCSR: build, set block, to_dense and mult", "[la]")
{
    // 3x3 matrix:
    // [4 1 0]
    // [2 5 0]
    // [0 0 6]
    const std::vector<std::pair<std::int32_t, std::int32_t>> entries
        = {{0, 0}, {0, 1}, {1, 0}, {1, 1}, {2, 2}};

    la::SparsityPattern pattern(imap(3));
    for (auto [r, c] : entries)
        pattern.insert(r, c);
    pattern.finalize();

    la::MatrixCSR<double> A(pattern);

    // Set the 2x2 block at rows {0,1} x cols {0,1}, then (2,2).
    std::vector<std::int32_t> rows01 = {0, 1};
    std::vector<std::int32_t> cols01 = {0, 1};
    std::vector<double> block01 = {4.0, 1.0, 2.0, 5.0};
    A.set(block01, rows01, cols01);

    std::vector<std::int32_t> row2 = {2};
    std::vector<std::int32_t> col2 = {2};
    std::vector<double> val2 = {6.0};
    A.set(val2, row2, col2);

    const auto dense = A.to_dense();
    REQUIRE(dense.size() == 9);
    std::vector<double> expected = {4, 1, 0, 2, 5, 0, 0, 0, 6};
    for (std::size_t i = 0; i < 9; ++i)
        REQUIRE(dense[i] == Catch::Approx(expected[i]));

    // mult: y = A x
    la::Vector<double> x(imap(3), 1);
    x.array()[0] = 1.0;
    x.array()[1] = 2.0;
    x.array()[2] = 3.0;
    la::Vector<double> y(imap(3), 1);
    y.set(0);
    A.mult(x, y);
    REQUIRE(y.array()[0] == Catch::Approx(4 * 1 + 1 * 2 + 0 * 3));
    REQUIRE(y.array()[1] == Catch::Approx(2 * 1 + 5 * 2 + 0 * 3));
    REQUIRE(y.array()[2] == Catch::Approx(0 * 1 + 0 * 2 + 6 * 3));

    // add accumulates: A += block again
    A.add(block01, rows01, cols01);
    const auto dense2 = A.to_dense();
    REQUIRE(dense2[0] == Catch::Approx(8.0));
    REQUIRE(dense2[4] == Catch::Approx(10.0));
}

TEST_CASE("CG: solves a small SPD system", "[la]")
{
    const std::int32_t n = 4;
    la::MatrixCSR<double> A = make_poisson(n);

    // Known solution and rhs.
    la::Vector<double> xstar(imap(n), 1);
    for (std::int32_t i = 0; i < n; ++i)
        xstar.array()[i] = static_cast<double>(i + 1);
    la::Vector<double> b(imap(n), 1);
    b.set(0);
    A.mult(xstar, b);

    la::Vector<double> x(imap(n), 1);
    x.set(0);
    la::KrylovSolver<double> solver;
    solver.set_operator(A.as_operator());
    solver.set_solver_type("cg");
    solver.set_tolerances(1e-10, 1e-14, 200);
    int it = solver.solve(x, b);
    REQUIRE(it > 0);
    for (std::int32_t i = 0; i < n; ++i)
        REQUIRE(std::abs(x.array()[i] - xstar.array()[i]) < 1e-8);
}

TEST_CASE("Jacobi and AMG preconditioned CG converge on a Poisson system", "[la]")
{
    const std::int32_t n = 10;
    la::MatrixCSR<double> A = make_poisson(n);

    // rhs = A * xstar with a smooth solution.
    std::vector<double> xstar;
    for (std::int32_t i = 0; i < n; ++i)
        xstar.push_back(std::sin((i + 1) * 0.5));

    auto xstar_v = la::Vector<double>(imap(n), 1);
    for (std::int32_t i = 0; i < n; ++i)
        xstar_v.array()[i] = xstar[i];
    la::Vector<double> b(imap(n), 1);
    b.set(0);
    A.mult(xstar_v, b);

    // Plain CG
    int plain_it;
    {
        la::Vector<double> x(imap(n), 1);
        x.set(0);
        la::KrylovSolver<double> solver;
        solver.set_operator(A.as_operator());
        solver.set_solver_type("cg");
        solver.set_tolerances(1e-10, 1e-14, 200);
        plain_it = solver.solve(x, b);
        REQUIRE(plain_it > 0);
        for (std::int32_t i = 0; i < n; ++i)
            REQUIRE(std::abs(x.array()[i] - xstar[i]) < 1e-8);
    }

    // Jacobi-preconditioned CG
    {
        la::Vector<double> x(imap(n), 1);
        x.set(0);
        la::KrylovSolver<double> solver;
        solver.set_operator(A);
        solver.set_solver_type("cg");
        solver.set_preconditioner_type("jacobi");
        solver.set_tolerances(1e-10, 1e-14, 200);
        int it = solver.solve(x, b);
        REQUIRE(it > 0);
        for (std::int32_t i = 0; i < n; ++i)
            REQUIRE(std::abs(x.array()[i] - xstar[i]) < 1e-8);
    }

    // AMG-preconditioned CG, which must converge in fewer iterations than
    // plain CG (verifies the amgcl preconditioner is actually applied).
    {
        la::Vector<double> x(imap(n), 1);
        x.set(0);
        la::KrylovSolver<double> solver;
        solver.set_operator(A);
        solver.set_solver_type("cg");
        solver.set_preconditioner_type("amg");
        solver.set_tolerances(1e-10, 1e-14, 200);
        int amg_it = solver.solve(x, b);
        REQUIRE(amg_it > 0);
        REQUIRE(amg_it < plain_it);
        for (std::int32_t i = 0; i < n; ++i)
            REQUIRE(std::abs(x.array()[i] - xstar[i]) < 1e-8);
    }
}

TEST_CASE("GMRES: solves a non-symmetric system", "[la]")
{
    // Non-symmetric 3x3 system.
    la::MatrixCSR<double> A = make_matrix(3,
        {{0, 0, 4.0}, {0, 1, 1.0}, {1, 0, 2.0}, {1, 1, 5.0}, {1, 2, 1.0},
            {2, 2, 6.0}});

    la::Vector<double> xstar(imap(3), 1);
    xstar.array()[0] = 1.0;
    xstar.array()[1] = 2.0;
    xstar.array()[2] = 3.0;
    la::Vector<double> b(imap(3), 1);
    b.set(0);
    A.mult(xstar, b);

    la::Vector<double> x(imap(3), 1);
    x.set(0);
    la::KrylovSolver<double> solver;
    solver.set_operator(A.as_operator());
    solver.set_solver_type("gmres");
    solver.set_tolerances(1e-10, 1e-14, 200);
    int it = solver.solve(x, b);
    REQUIRE(it > 0);
    for (std::int32_t i = 0; i < 3; ++i)
        REQUIRE(std::abs(x.array()[i] - xstar.array()[i]) < 1e-8);
}

TEST_CASE("MatrixCSR: expanded block mode gives a scalar matrix", "[la]")
{
    la::SparsityPattern pattern(imap(2), 2);
    std::vector<std::int32_t> diag = {0, 1};
    pattern.insert_diagonal(diag);
    pattern.finalize();
    la::MatrixCSR<double> A(pattern);
    REQUIRE_NOTHROW(A); // compact mode is fine
    la::MatrixCSR<double> B(pattern, la::BlockMode::expanded);
    REQUIRE(B.block_size() == std::array<int, 2> {1, 1});
    REQUIRE(B.num_owned_rows() == 4);
}

TEST_CASE("KrylovSolver: without an initial guess x is replaced by the solution", "[la]")
{
    // A caller that reuses a vector — a previous solution, a previous time
    // level — must get the new solution in it, not the new solution added to
    // the old one. The iterations accumulate into `x`, so a cold solve has
    // to start from zero whatever the vector held.
    constexpr std::int32_t n = 20;
    std::vector<std::tuple<std::int32_t, std::int32_t, double>> entries;
    for (std::int32_t i = 0; i < n; ++i) {
        entries.emplace_back(i, i, 4.0);
        if (i > 0)
            entries.emplace_back(i, i - 1, -1.0);
        if (i + 1 < n)
            entries.emplace_back(i, i + 1, -1.0);
    }
    const auto A = make_matrix(n, entries);
    la::Vector<double> b(imap(n), 1);
    for (std::int32_t i = 0; i < n; ++i)
        b.array()[static_cast<std::size_t>(i)] = 1.0;

    la::KrylovSolver<double> solver;
    solver.set_operator(A);
    solver.set_solver_type("cg");
    solver.set_tolerances(1e-12, 1e-14, 1000);

    la::Vector<double> cold(imap(n), 1);
    cold.set(0);
    solver.set_initial_guess(false);
    REQUIRE(solver.solve(cold, b) > 0);
    const std::vector<double> expected(cold.array().begin(), cold.array().end());

    auto check = [&](const la::Vector<double>& x) {
        for (std::int32_t i = 0; i < n; ++i)
            REQUIRE(x.array()[static_cast<std::size_t>(i)]
                == Catch::Approx(expected[static_cast<std::size_t>(i)]).margin(1e-10));
    };

    // Stale contents, no initial guess: the result must not depend on them.
    la::Vector<double> stale(imap(n), 1);
    for (std::int32_t i = 0; i < n; ++i)
        stale.array()[static_cast<std::size_t>(i)] = 1.0 + 0.01 * i;
    REQUIRE(solver.solve(stale, b) > 0);
    check(stale);

    // The same contents as an initial guess are legitimate and converge to
    // the same solution.
    solver.set_initial_guess(true);
    REQUIRE(solver.solve(stale, b) >= 0);
    check(stale);
}

TEST_CASE("GMRES: converges on a system that needs more than one restart",
    "[la]")
{
    // A 1D Laplacian of 100 unknowns needs hundreds of unpreconditioned
    // iterations, so the restarted (m = 30) Arnoldi loop runs to its full
    // Krylov dimension repeatedly. The Hessenberg matrix holds only the
    // columns that loop filled, and the back-substitution has to stop at the
    // last of them: the loop variable ends one past it. Reading that column
    // corrupts the update, and the solve then exhausts its iteration cap
    // without ever reaching the tolerance.
    constexpr std::int32_t n = 100;
    la::MatrixCSR<double> A = make_poisson(n);

    // A u = A 1 has the solution u = 1.
    la::Vector<double> xstar(imap(n), 1);
    xstar.set(1.0);
    la::Vector<double> b(imap(n), 1);
    b.set(0);
    A.mult(xstar, b);

    la::Vector<double> x(imap(n), 1);
    x.set(0);
    la::KrylovSolver<double> solver;
    solver.set_operator(A.as_operator());
    solver.set_solver_type("gmres");
    solver.set_tolerances(1e-10, 1e-14, 2000);
    const int it = solver.solve(x, b);
    INFO("GMRES iterations: " << it << " of 2000");

    // The contract of a solve that converged: it stops below the cap.
    REQUIRE(it < 2000);

    double err = 0;
    for (std::int32_t i = 0; i < n; ++i)
        err = std::max(err, std::abs(x.array()[i] - 1.0));
    INFO("max |u - 1| = " << err);
    REQUIRE(err < 1e-6);
}
