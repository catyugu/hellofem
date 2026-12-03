// hellofem::la — the solve of a linear system, kept across calls
// SPDX-License-Identifier: MIT

#pragma once

#include "KrylovSolver.h"
#include "MatrixCSR.h"
#include "Vector.h"
#include "direct.h"

#include <array>
#include <string_view>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace hellofem::la {

    /// Settings of a linear solve: the method, its preconditioner and its
    /// tolerances.
    ///
    /// `solver_type` is a provider and method, such as "hellofem.cg",
    /// "superlu.lu", "eigen.ldlt", "mkl.lu", or "mkl.ldlt". The direct
    /// methods do not use a preconditioner.
    struct LinearSettings {
        std::string solver_type = "hellofem.cg";
        std::string preconditioner_type = "amg";
        double rtol = 1e-12;
        double atol = 1e-14;
        int max_iterations = 2000;

        bool operator==(const LinearSettings&) const = default;
    };

    /// The solve of `A x = b`, keeping what it built for `A`: the
    /// factorization of a direct solve, the preconditioner of an iterative
    /// one.
    ///
    /// Direct methods keep their symbolic analysis while the CSR structure
    /// stays the same, and their numeric factorization while values agree.
    ///
    /// @tparam T Scalar type of the system.
    template <typename T>
    class LinearSolver {
    public:
        /// Solve `A x = b`, taking `x` as the initial guess when
        /// `warm_start`.
        /// @param[in,out] x On entry the initial guess, on exit the solution.
        /// @return Iterations used (0 for a direct solve).
        int solve(const MatrixCSR<T>& A, Vector<T>& x, const Vector<T>& b,
            bool warm_start, const LinearSettings& settings)
        {
            constexpr std::string_view provider = "hellofem.";
            if (std::string_view(settings.solver_type).starts_with(provider)) {
                if (not krylov_ or settings != settings_ or not same_pattern(A)
                    or values_ != A.values()) {
                    auto solver = std::make_unique<KrylovSolver<T>>();
                    solver->set_solver_type(
                        std::string_view(settings.solver_type).substr(provider.size()));
                    solver->set_operator(A);
                    if (settings.preconditioner_type != "none")
                        solver->set_preconditioner_type(settings.preconditioner_type);
                    remember_pattern(A, settings);
                    values_ = A.values();
                    krylov_ = std::move(solver);
                    direct_.reset();
                }
                krylov_->set_initial_guess(warm_start);
                return krylov_->solve(x, b);
            }

            if constexpr (std::is_same_v<T, double>) {
                if (not direct_ or settings.solver_type != settings_.solver_type
                    or not same_pattern(A)) {
                    direct_.reset();
                    auto solver = std::make_unique<DirectSolver>(settings.solver_type, A);
                    remember_pattern(A, settings);
                    values_.clear();
                    krylov_.reset();
                    direct_ = std::move(solver);
                    direct_->factorize(A.values());
                    values_ = A.values();
                }
                else if (values_ != A.values()) {
                    values_.clear();
                    direct_->factorize(A.values());
                    values_ = A.values();
                }
                direct_->solve(x, b);
                return 0;
            }
            else {
                throw std::runtime_error("Solver '" + settings.solver_type
                    + "' is unavailable for this scalar type.");
            }
        }

    private:
        bool same_pattern(const MatrixCSR<T>& A) const
        {
            const auto& graph = A.shared_graph();
            return blocks_ == A.block_size() and columns_ == A.index_map(1)->size_local()
                and (pattern_ == graph
                    or (pattern_->offsets == graph->offsets and pattern_->columns == graph->columns));
        }

        void remember_pattern(const MatrixCSR<T>& A, const LinearSettings& settings)
        {
            settings_ = settings;
            pattern_ = A.shared_graph();
            blocks_ = A.block_size();
            columns_ = A.index_map(1)->size_local();
        }

        std::unique_ptr<DirectSolver> direct_;
        std::unique_ptr<KrylovSolver<T>> krylov_;
        LinearSettings settings_;
        std::shared_ptr<const CsrGraph<>> pattern_;
        std::array<int, 2> blocks_ {};
        int columns_ = 0;

        /// The values of the operator the solve was built for.
        std::vector<T> values_;
    };

} // namespace hellofem::la
