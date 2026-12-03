// hellofem::la — direct sparse solve of an assembled system
// SPDX-License-Identifier: MIT

#pragma once

#include "MatrixCSR.h"
#include "Vector.h"

#include <memory>
#include <span>
#include <string_view>

namespace hellofem::la {

    /// Sparse symbolic analysis and numerical factorization for a named method.
    class DirectSolver {
    public:
        /// Analyze a square matrix's pattern for superlu.lu, eigen.ldlt
        /// (symmetric positive definite), mkl.lu, or mkl.ldlt (symmetric).
        /// The MKL methods require an MKL-enabled build.
        DirectSolver(std::string_view method, const MatrixCSR<double>& A);
        ~DirectSolver();

        DirectSolver(const DirectSolver&) = delete;
        DirectSolver& operator=(const DirectSolver&) = delete;

        /// Factorize values in the analyzed matrix's original CSR layout.
        void factorize(std::span<const double> values);

        /// Solve A x = b with the most recent successful factorization.
        void solve(Vector<double>& x, const Vector<double>& b) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace hellofem::la
