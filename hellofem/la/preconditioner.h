// hellofem::la — preconditioners
// SPDX-License-Identifier: MIT

#pragma once

#include "MatrixCSR.h"

#include <Eigen/IterativeLinearSolvers>
#include <Eigen/Sparse>
#include <Eigen/SparseLU>
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4701)
#endif

#include <amgcl/adapter/block_matrix.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/ruge_stuben.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/gauss_seidel.hpp>
#include <amgcl/value_type/static_matrix.hpp>

#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include <algorithm>
#include <cassert>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace hellofem::la {

    /// Abstract preconditioner: `y := P x`, where P is an approximate
    /// inverse of the operator.
    template <typename T>
    class Preconditioner {
    public:
        /// Destructor
        virtual ~Preconditioner() = default;

        /// Apply the preconditioner.
        /// @param[in] x Input vector.
        /// @param[out] y Result `P x`.
        virtual void apply(const Vector<T>& x, Vector<T>& y) const = 0;
    };

    /// Jacobi preconditioner: pointwise (scalar) for bs == {1,1}, or
    /// block-Jacobi (per-block diagonal inverse) for blocked matrices.
    ///
    /// `y[i] = x[i] / A(i,i)` for scalar matrices; for blocked matrices
    /// each block row is multiplied by the inverse of its diagonal block.
    template <typename T>
    class JacobiPreconditioner : public Preconditioner<T> {
    public:
        /// Build from a matrix.
        /// @param[in] A The matrix.
        explicit JacobiPreconditioner(const MatrixCSR<T>& A)
        {
            const auto [bs0, bs1] = A.block_size();
            if (bs0 == 1 and bs1 == 1) {
                _bs = 1;
                const std::int32_t nrows = A.num_owned_rows();
                _inv_diag.resize(nrows);
                const auto& row_ptr = A.row_ptr();
                const auto& cols = A.cols();
                const auto& values = A.values();
                for (std::int32_t r = 0; r < nrows; ++r) {
                    auto cit0 = cols.begin() + row_ptr[r];
                    auto cit1 = cols.begin() + row_ptr[r + 1];
                    auto it = std::lower_bound(cit0, cit1, r);
                    if (it == cit1 or *it != r)
                        throw std::runtime_error("Matrix has no diagonal entry.");
                    const std::size_t d = std::ranges::distance(cols.begin(), it);
                    _inv_diag[r] = T(1) / values[d];
                }
            }
            else if (bs0 == bs1) {
                // Block-Jacobi: invert each bs x bs diagonal block.
                _bs = bs0;
                const auto S = A.to_scalar();
                const std::int32_t nrows_b = S.num_owned_rows();
                const std::int32_t nblocks = nrows_b / bs0;
                _inv_diag.resize(static_cast<std::size_t>(nblocks) * bs0 * bs1,
                    0);
                const auto& row_ptr = S.row_ptr();
                const auto& cols = S.cols();
                const auto& values = S.values();
                for (std::int32_t b = 0; b < nblocks; ++b) {
                    // Diagonal block entries: S[b*bs+i0][b*bs+i1].
                    std::vector<T> D(static_cast<std::size_t>(bs0 * bs1), 0);
                    bool ok = true;
                    for (int i0 = 0; i0 < bs0; ++i0) {
                        const std::int32_t r = b * bs0 + i0;
                        auto cit0 = cols.begin() + row_ptr[r];
                        auto cit1 = cols.begin() + row_ptr[r + 1];
                        for (int i1 = 0; i1 < bs1; ++i1) {
                            auto it = std::lower_bound(cit0, cit1, b * bs1 + i1);
                            if (it == cit1 or *it != b * bs1 + i1) {
                                ok = false;
                                break;
                            }
                            const std::size_t d
                                = std::ranges::distance(cols.begin(), it);
                            D[static_cast<std::size_t>(i0 * bs1 + i1)] = values[d];
                        }
                        if (!ok)
                            break;
                    }
                    if (!ok)
                        throw std::runtime_error(
                            "Blocked matrix has no diagonal block.");
                    // Invert the bs x bs block (generic 1/2/3).
                    std::vector<T> Din(static_cast<std::size_t>(bs0 * bs1), 0);
                    _inv_block(D, bs0, Din);
                    for (int i0 = 0; i0 < bs0; ++i0)
                        for (int i1 = 0; i1 < bs1; ++i1)
                            _inv_diag[static_cast<std::size_t>(b) * bs0 * bs1
                                + i0 * bs1 + i1]
                                = Din[static_cast<std::size_t>(i0 * bs1 + i1)];
                }
            }
            else {
                throw std::runtime_error(
                    "Jacobi preconditioner requires a square block size.");
            }
        }

        /// Apply `y = inv(diag(A)) * x`.
        void apply(const Vector<T>& x, Vector<T>& y) const override
        {
            const auto& xa = x.array();
            auto& ya = y.array();
            if (_bs == 1) {
                assert(ya.size() >= _inv_diag.size());
                for (std::size_t i = 0; i < _inv_diag.size(); ++i)
                    ya[i] = _inv_diag[i] * xa[i];
            }
            else {
                // Block-Jacobi: y[block*i0] = sum_i1 Din[i0][i1] x[block*i1].
                // `_inv_diag` holds one bs*bs block inverse per scalar block.
                const std::size_t nblocks = _inv_diag.size() / (_bs * _bs);
                for (std::size_t b = 0; b < nblocks; ++b)
                    for (int i0 = 0; i0 < _bs; ++i0) {
                        T acc {0};
                        for (int i1 = 0; i1 < _bs; ++i1)
                            acc += _inv_diag[b * static_cast<std::size_t>(_bs * _bs)
                                       + static_cast<std::size_t>(i0 * _bs + i1)]
                                * xa[b * static_cast<std::size_t>(_bs) + i1];
                        ya[b * static_cast<std::size_t>(_bs) + i0] = acc;
                    }
            }
        }

    private:
        /// Invert a small dense matrix (bs x bs) into `Din`.
        static void _inv_block(const std::vector<T>& D, int n,
            std::vector<T>& Din)
        {
            switch (n) {
            case 1:
                Din[0] = T(1) / D[0];
                break;
            case 2: {
                const T det = D[0] * D[3] - D[1] * D[2];
                Din[0] = D[3] / det;
                Din[1] = -D[1] / det;
                Din[2] = -D[2] / det;
                Din[3] = D[0] / det;
                break;
            }
            case 3: {
                // Inverse via cofactors (only used for bs=3 blocks).
                const T a = D[0], b = D[1], c = D[2];
                const T d = D[3], e = D[4], f = D[5];
                const T g = D[6], h = D[7], i = D[8];
                const T det = a * (e * i - f * h) - b * (d * i - f * g)
                    + c * (d * h - e * g);
                Din[0] = (e * i - f * h) / det;
                Din[1] = (c * h - b * i) / det;
                Din[2] = (b * f - c * e) / det;
                Din[3] = (f * g - d * i) / det;
                Din[4] = (a * i - c * g) / det;
                Din[5] = (c * d - a * f) / det;
                Din[6] = (d * h - e * g) / det;
                Din[7] = (b * g - a * h) / det;
                Din[8] = (a * e - b * d) / det;
                break;
            }
            default:
                throw std::runtime_error(
                    "Block-Jacobi supports block sizes up to 3.");
            }
        }

        // Block size (1 for pointwise Jacobi)
        int _bs = 1;

        // Inverse diagonal: pointwise (bs=1) or per-block (bs>1), stored
        // as [block][i0][i1] row-major.
        std::vector<T> _inv_diag;
    };

    /// Incomplete LU (ILU(0)) preconditioner via Eigen's `IncompleteLUT`,
    /// operating on the scalar expansion of the matrix.
    template <typename T>
    class IluPreconditioner : public Preconditioner<T> {
    public:
        /// Build the ILU factorization from a matrix.
        /// @param[in] A The matrix to precondition.
        explicit IluPreconditioner(const MatrixCSR<T>& A)
        {
            const auto S = A.to_scalar();
            const std::int32_t nrows = S.num_owned_rows();

            // Fill an Eigen sparse matrix from the scalar CSR.
            Eigen::SparseMatrix<T> E(nrows, nrows);
            std::vector<Eigen::Triplet<T>> triplets;
            triplets.reserve(static_cast<std::size_t>(S.cols().size()));
            for (std::int32_t r = 0; r < nrows; ++r)
                for (std::int64_t j = S.row_ptr()[r]; j < S.row_ptr()[r + 1]; ++j)
                    triplets.emplace_back(r, S.cols()[static_cast<std::size_t>(j)],
                        S.values()[static_cast<std::size_t>(j)]);
            E.setFromTriplets(triplets.begin(), triplets.end());

            _ilu.compute(E);
        }

        /// Apply `y = ILU^{-1} x`.
        void apply(const Vector<T>& x, Vector<T>& y) const override
        {
            Eigen::Map<const Eigen::VectorX<T>> xe(
                const_cast<T*>(x.array().data()), static_cast<Eigen::Index>(x.array().size()));
            Eigen::Map<Eigen::VectorX<T>> ye(y.array().data(),
                static_cast<Eigen::Index>(y.array().size()));
            ye = _ilu.solve(xe);
        }

    private:
        // Eigen ILU factorization
        Eigen::IncompleteLUT<T> _ilu;
    };

    /// Algebraic multigrid preconditioner via amgcl.
    ///
    /// A scalar matrix is handed to amgcl as it is. A blocked matrix keeps
    /// its block structure: amgcl gets the block-valued view of the same
    /// entries, so that the aggregation and the smoother both work on whole
    /// blocks — the dofs of one node of a vector field. Coarsening the
    /// scalar expansion of the same matrix instead splits a node's
    /// components over different aggregates, and the hierarchy then barely
    /// helps: for a vector operator such as elasticity the Krylov iteration
    /// needs a multiple of the iterations of the block hierarchy for the
    /// same solution.
    ///
    /// The scalar hierarchy coarsens classically (Ruge-Stüben): it splits the
    /// variables into coarse and fine ones and interpolates from the strongly
    /// coupled neighbours, so the Krylov iteration stays flat as the problem
    /// grows. Smoothed aggregation instead groups whole neighbourhoods into
    /// one aggregate and interpolates from a single constant per aggregate,
    /// which on a scalar operator leaves the iteration growing with the
    /// problem. On a box at second order, smoothed aggregation needed 22
    /// iterations at 4913 unknowns and 51 at 68921, while amgcl's own solver
    /// built on the same aggregation reproduced those counts exactly — so the
    /// difference is the coarsening, not this wrapper — and classical
    /// coarsening holds 5 to 7 over the same range. Ruge-Stüben cannot
    /// coarsen a block-valued matrix, so the vector hierarchy keeps smoothed
    /// aggregation, where the blocks themselves carry the coupling.
    ///
    /// The smoother is a symmetric Gauss-Seidel sweep: unlike amgcl's
    /// default damped Jacobi it carries no damping the operator has to
    /// satisfy, so it stays a smoother at every level of every hierarchy.
    /// Damped Jacobi converges only while its damping stays below
    /// 2 / lambda_max(D^-1 A), and that limit moves with the operator:
    /// measured lambda_max(D^-1 A) = 3.8 on a clamped elasticity system puts
    /// it at 0.52, below amgcl's default 0.72, and the V-cycle then
    /// amplifies the error instead of smoothing it (646 Krylov iterations
    /// where the Gauss-Seidel hierarchy needs 84).
    ///
    /// @tparam T Scalar type of the system.
    /// @tparam Block Block size of the matrix. A matrix of another block
    /// size is preconditioned on its scalar expansion.
    template <typename T, unsigned Block = 1>
    class AmgPreconditioner : public Preconditioner<T> {
    public:
        /// Build the AMG hierarchy from a matrix.
        /// @param[in] A The matrix to precondition.
        explicit AmgPreconditioner(const MatrixCSR<T>& A)
        {
            const auto [bs0, bs1] = A.block_size();
            if (bs0 == 1 and bs1 == 1) {
                // Scalar matrix: hand amgcl the CSR arrays directly
                // (amgcl's crs view constructor deep-copies).
                auto M = std::make_shared<ScalarMatrix>(
                    static_cast<std::size_t>(A.num_owned_rows()),
                    static_cast<std::size_t>(A.index_map(1)->size_local()),
                    A.row_ptr(), A.cols(), A.values());
                typename ScalarAmg::params amg_params;
                amg_params.coarse_enough = scalar_coarse_enough;
                _amg = std::make_shared<ScalarAmg>(M, amg_params);
                return;
            }

            // Blocked matrix: expand the blocks to scalar CSR, which is the
            // layout amgcl's block adapter reads its blocks back from.
            const std::size_t nrows = static_cast<std::size_t>(
                A.num_owned_rows());
            const std::size_t nrows_b = nrows * bs0;
            const std::size_t ncols_b = static_cast<std::size_t>(
                                            A.index_map(1)->size_local())
                * bs1;
            std::vector<std::int64_t> row_ptr2(nrows_b + 1, 0);
            std::vector<std::int32_t> cols2;
            std::vector<T> values2;
            cols2.reserve(A.cols().size() * bs1);
            values2.reserve(A.values().size());

            for (std::size_t r = 0; r < nrows; ++r) {
                for (int i0 = 0; i0 < bs0; ++i0) {
                    row_ptr2[r * bs0 + i0 + 1] = row_ptr2[r * bs0 + i0];
                    for (std::int64_t j = A.row_ptr()[r]; j < A.row_ptr()[r + 1];
                        ++j) {
                        for (int i1 = 0; i1 < bs1; ++i1) {
                            cols2.push_back(A.cols()[j] * bs1 + i1);
                            values2.push_back(
                                A.values()[j * bs0 * bs1 + i0 * bs1 + i1]);
                            ++row_ptr2[r * bs0 + i0 + 1];
                        }
                    }
                }
            }

            auto M = std::make_shared<ScalarMatrix>(
                nrows_b, ncols_b, row_ptr2, cols2, values2);
            if (bs0 == static_cast<int>(Block)
                and bs1 == static_cast<int>(Block)) {
                // The sweep runs row by row anyway (a V-cycle is sequential),
                // so skip the fancy scheduling amgcl builds for a parallel one.
                _block = std::make_shared<BlockAmg>(
                    amgcl::adapter::block_matrix<BlockValue>(*M),
                    typename BlockAmg::params {});
            }
            else {
                _amg = std::make_shared<ScalarAmg>(M);
            }
        }

        /// Apply one AMG V-cycle: `y = AMG(x)` (clears y internally).
        void apply(const Vector<T>& x, Vector<T>& y) const override
        {
            if constexpr (Block == 1) {
                _amg->apply(x.array(), y.array());
            }
            else {
                if (_block) {
                    _block->apply(
                        amgcl::backend::reinterpret_as_rhs<BlockValue>(x.array()),
                        amgcl::backend::reinterpret_as_rhs<BlockValue>(y.array()));
                    return;
                }
                _amg->apply(x.array(), y.array());
            }
        }

    private:
        /// Rows at which the scalar hierarchy stops coarsening.
        ///
        /// amgcl takes its own threshold from its coarse solver's report about
        /// itself — 3000 for a scalar double (`solver::skyline_lu`) — which
        /// leaves most of a small system in one skyline factorization: on the
        /// app's 3D heat operator a system of 765 to 2805 unknowns did not
        /// coarsen at all, and the setup of 6027 to 17019 unknowns went into
        /// factorizing a coarse level of 1300 to 2500 rows whose cost follows
        /// its profile width rather than its row count (135 ms at 7749
        /// unknowns against 40 ms at 17019, with the Krylov count flat). At
        /// 1000 rows the same operator gains one or two levels and its setup
        /// falls two to three times over 1k to 15k unknowns and a tenth at
        /// 155k, at an unchanged Krylov count and an unchanged solution.
        ///
        /// The block hierarchy keeps amgcl's default: the app's vector fields
        /// solve directly, so that path is not measured.
        static constexpr unsigned scalar_coarse_enough = 1000;

        using ScalarBackend = amgcl::backend::builtin<T>;
        using ScalarMatrix = typename ScalarBackend::matrix;
        using ScalarAmg = amgcl::amg<ScalarBackend,
            amgcl::coarsening::ruge_stuben, amgcl::relaxation::gauss_seidel>;
        using BlockValue = amgcl::static_matrix<T, Block, Block>;
        using BlockBackend = amgcl::backend::builtin<BlockValue>;
        using BlockAmg = amgcl::amg<BlockBackend,
            amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::gauss_seidel>;

        // The hierarchies: `_amg` on the scalar system, `_block` on the
        // block-valued one. A blocked matrix of a size other than `Block`
        // falls back to `_amg`, so a preconditioner whose `Block` does not
        // match its matrix still works.
        std::shared_ptr<ScalarAmg> _amg;
        std::shared_ptr<BlockAmg> _block;
    };

    /// The AMG preconditioner of a matrix, on the block structure of the
    /// matrix where it has one (see `AmgPreconditioner`). The block sizes are
    /// the ones the block-Jacobi preconditioner inverts.
    template <typename T>
    std::shared_ptr<Preconditioner<T>> make_amg_preconditioner(
        const MatrixCSR<T>& A)
    {
        const auto [bs0, bs1] = A.block_size();
        if (bs0 == bs1 and bs0 == 2)
            return std::make_shared<AmgPreconditioner<T, 2>>(A);
        if (bs0 == bs1 and bs0 == 3)
            return std::make_shared<AmgPreconditioner<T, 3>>(A);
        return std::make_shared<AmgPreconditioner<T>>(A);
    }

    /// The ILU(0) preconditioner of a matrix: MKL's `dcsrilu0` where the build
    /// has MKL, Eigen's `IncompleteLUT` otherwise. A caller asks for an ILU and
    /// does not name a library; the definition is in `ilu.cpp`.
    std::shared_ptr<Preconditioner<double>> make_ilu_preconditioner(
        const MatrixCSR<double>& A);

    template <typename T>
    std::shared_ptr<Preconditioner<T>> make_ilu_preconditioner(
        const MatrixCSR<T>& A)
    {
        // MKL's routine is real double only; every other scalar is Eigen's.
        if constexpr (std::is_same_v<T, double>)
            return make_ilu_preconditioner(A);
        else
            return std::make_shared<IluPreconditioner<T>>(A);
    }

} // namespace hellofem::la
