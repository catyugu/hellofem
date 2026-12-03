// hellofem::la — direct sparse solve of an assembled system
// SPDX-License-Identifier: MIT

#include "direct.h"

#include <Eigen/SparseCholesky>
#include <slu_ddefs.h>
#include <spdlog/spdlog.h>

#ifdef HELLOFEM_WITH_PARDISO
#include <mkl_pardiso.h>
#endif

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace hellofem::la {
    namespace {

        enum class Storage { csc, csr, upper_csr };

        // Bind positions in the compact FEM matrix to the solver's scalar layout.
        // A stored zero remains part of the graph when its value changes.
        template <typename Index>
        struct SparseStorage {
            SparseStorage(const MatrixCSR<double>& A, Storage layout)
                : size(A.num_owned_rows() * A.block_size()[0])
                , offsets(static_cast<std::size_t>(size) + 1, 0)
            {
                const auto [bs0, bs1] = A.block_size();
                const auto visit = [&](auto entry) {
                    for (int r = 0; r < A.num_owned_rows(); ++r)
                        for (int i = 0; i < bs0; ++i)
                            for (auto k = A.row_ptr()[r]; k < A.row_ptr()[r + 1]; ++k)
                                for (int j = 0; j < bs1; ++j) {
                                    const int row = r * bs0 + i;
                                    const int col = A.cols()[k] * bs1 + j;
                                    const auto source = static_cast<std::size_t>((k * bs0 + i) * bs1 + j);
                                    if (layout == Storage::csc)
                                        entry(col, row, source);
                                    else if (layout != Storage::upper_csr or row <= col)
                                        entry(row, col, source);
                                }
                };
                if (not std::in_range<Index>(A.values().size()))
                    throw std::runtime_error("The sparse matrix exceeds the solver's index range.");
                visit([&](int outer, int, std::size_t) { ++offsets[outer + 1]; });
                std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
                indices.resize(offsets.back());
                source_positions.resize(indices.size());
                values.resize(indices.size());
                auto next = offsets;
                visit([&](int outer, int inner, std::size_t source) {
                    const auto k = next[outer]++;
                    indices[k] = inner;
                    source_positions[k] = source;
                });
                update(A.values());
            }

            void update(std::span<const double> input)
            {
                for (std::size_t k = 0; k < values.size(); ++k)
                    values[k] = input[source_positions[k]];
            }

            int size;
            std::vector<Index> offsets;
            std::vector<Index> indices;
            std::vector<std::size_t> source_positions;
            std::vector<double> values;
        };

        struct SuperLu {
            explicit SuperLu(const MatrixCSR<double>& A)
                : storage(A, Storage::csc)
                , perm_c(storage.size)
                , perm_r(storage.size)
                , etree(storage.size)
            {
                NCformat csc {storage.offsets.back(), storage.values.data(),
                    storage.indices.data(), storage.offsets.data()};
                SuperMatrix matrix {SLU_NC, SLU_D, SLU_GE, storage.size, storage.size, &csc};
                set_default_options(&options);
                options.ColPerm = MMD_AT_PLUS_A;
                get_perm_c(options.ColPerm, &matrix, perm_c.data());
                sp_preorder(&options, &matrix, perm_c.data(), etree.data(), &ordered);
                options.Fact = SamePattern;
            }

            SuperLu(const SuperLu&) = delete;
            SuperLu& operator=(const SuperLu&) = delete;

            ~SuperLu()
            {
                clear_factors();
                Destroy_CompCol_Permuted(&ordered);
            }

            void factorize(std::span<const double> values)
            {
                storage.update(values);
                clear_factors();
                GlobalLU_t workspace {};
                SuperLUStat_t stats;
                StatInit(&stats);
                int_t info = 0;
                dgstrf(&options, &ordered, sp_ienv(2), sp_ienv(1), etree.data(),
                    nullptr, 0, perm_c.data(), perm_r.data(), &lower, &upper,
                    &workspace, &stats, &info);
                StatFree(&stats);
                if (info != 0)
                    throw std::runtime_error("superlu.lu factorization failed (info "
                        + std::to_string(info) + ").");
            }

            void solve(Vector<double>& x, const Vector<double>& b)
            {
                if (&x != &b)
                    std::ranges::copy(b.array(), x.array().begin());
                DNformat data {storage.size, x.array().data()};
                SuperMatrix rhs {SLU_DN, SLU_D, SLU_GE, storage.size, 1, &data};
                SuperLUStat_t stats;
                StatInit(&stats);
                int info = 0;
                dgstrs(NOTRANS, &lower, &upper, perm_c.data(), perm_r.data(), &rhs,
                    &stats, &info);
                StatFree(&stats);
                if (info != 0)
                    throw std::runtime_error("superlu.lu solve failed (info "
                        + std::to_string(info) + ").");
            }

            void clear_factors()
            {
                if (lower.Store)
                    Destroy_SuperNode_Matrix(&lower);
                if (upper.Store)
                    Destroy_CompCol_Matrix(&upper);
                lower = {};
                upper = {};
            }

            SparseStorage<int_t> storage;
            std::vector<int> perm_c;
            std::vector<int> perm_r;
            std::vector<int> etree;
            superlu_options_t options {};
            SuperMatrix ordered {};
            SuperMatrix lower {};
            SuperMatrix upper {};
        };

        struct EigenLdlt {
            using Matrix = Eigen::SparseMatrix<double, Eigen::ColMajor, std::int64_t>;

            explicit EigenLdlt(const MatrixCSR<double>& A)
                : storage(A, Storage::csc)
                , matrix(Eigen::Map<const Matrix>(storage.size, storage.size,
                      static_cast<Eigen::Index>(storage.values.size()), storage.offsets.data(),
                      storage.indices.data(), storage.values.data()))
            {
                solver.analyzePattern(matrix);
            }

            void factorize(std::span<const double> values)
            {
                for (std::size_t k = 0; k < storage.source_positions.size(); ++k)
                    matrix.valuePtr()[k] = values[storage.source_positions[k]];
                solver.factorize(matrix);
                if (solver.info() != Eigen::Success or not(solver.vectorD().array() > 0.0).all())
                    throw std::runtime_error("eigen.ldlt requires a positive-definite matrix.");
            }

            void solve(Vector<double>& x, const Vector<double>& b)
            {
                const Eigen::Map<const Eigen::VectorXd> rhs(b.array().data(), storage.size);
                Eigen::Map<Eigen::VectorXd> solution(x.array().data(), storage.size);
                solution = solver.solve(rhs).eval();
            }

            SparseStorage<std::int64_t> storage;
            Matrix matrix;
            Eigen::SimplicialLDLT<Matrix, Eigen::Upper> solver;
        };

#ifdef HELLOFEM_WITH_PARDISO
        struct Pardiso {
            Pardiso(const MatrixCSR<double>& A, MKL_INT type)
                : storage(A, type == -2 ? Storage::upper_csr : Storage::csr)
                , size(storage.size)
                , mtype(type)
            {
                iparm[0] = 1;
                iparm[1] = 2;
                iparm[9] = 13;
                iparm[34] = 1;
                if (const auto error = run(11)) {
                    run(-1);
                    fail("analysis", error);
                }
            }

            Pardiso(const Pardiso&) = delete;
            Pardiso& operator=(const Pardiso&) = delete;

            ~Pardiso() { run(-1); }

            void factorize(std::span<const double> values)
            {
                storage.update(values);
                if (const auto error = run(22))
                    fail("factorization", error);
            }

            void solve(Vector<double>& x, const Vector<double>& b)
            {
                std::vector<double> rhs(b.array().begin(), b.array().end());
                if (const auto error = run(33, rhs.data(), x.array().data()))
                    fail("solve", error);
            }

            [[noreturn]] void fail(const char* phase, MKL_INT error) const
            {
                const char* name = mtype == -2 ? "mkl.ldlt" : "mkl.lu";
                throw std::runtime_error(std::string(name) + " " + phase
                    + " failed (error " + std::to_string(error) + ").");
            }

            MKL_INT run(MKL_INT phase, double* b = nullptr, double* x = nullptr)
            {
                MKL_INT maxfct = 1, mnum = 1, nrhs = 1, msglvl = 0, error = 0;
                pardiso(handle, &maxfct, &mnum, &mtype, &phase, &size,
                    storage.values.data(), storage.offsets.data(), storage.indices.data(),
                    nullptr, &nrhs, iparm, &msglvl, b, x, &error);
                return error;
            }

            SparseStorage<MKL_INT> storage;
            MKL_INT size;
            MKL_INT mtype;
            void* handle[64] = {};
            MKL_INT iparm[64] = {};
        };
#endif

    } // namespace

    struct DirectSolver::Impl {
        using Backend = std::variant<std::monostate, SuperLu, EigenLdlt
#ifdef HELLOFEM_WITH_PARDISO
            , Pardiso
#endif
            >;

        static Backend analyze(std::string_view method, const MatrixCSR<double>& A)
        {
#ifndef HELLOFEM_WITH_PARDISO
            if (method == "mkl.lu" or method == "mkl.ldlt")
                throw std::runtime_error(std::string(method) + " requires an MKL-enabled build.");
#endif
            if (method != "superlu.lu" and method != "eigen.ldlt"
                and method != "mkl.lu" and method != "mkl.ldlt")
                throw std::runtime_error("Unknown linear solver '" + std::string(method) + "'.");

            const auto [bs0, bs1] = A.block_size();
            const int rows = A.num_owned_rows() * bs0;
            if (rows != A.index_map(1)->size_local() * bs1)
                throw std::runtime_error("A direct solver requires a square matrix.");
            spdlog::debug("{} symbolic analysis: {} rows, {} stored coefficients",
                method, rows, A.values().size());
            if (rows == 0)
                return {};
            if (method == "superlu.lu")
                return Backend(std::in_place_type<SuperLu>, A);
            if (method == "eigen.ldlt")
                return Backend(std::in_place_type<EigenLdlt>, A);
#ifdef HELLOFEM_WITH_PARDISO
            return Backend(std::in_place_type<Pardiso>, A, method == "mkl.ldlt" ? -2 : 11);
#else
            throw std::runtime_error("Unknown linear solver '" + std::string(method) + "'.");
#endif
        }

        Impl(std::string_view method, const MatrixCSR<double>& A)
            : backend(analyze(method, A))
            , name(method)
            , size(static_cast<std::size_t>(A.num_owned_rows()) * A.block_size()[0])
            , entries(A.values().size())
        {
        }

        Backend backend;
        std::string name;
        std::size_t size;
        std::size_t entries;
        bool factorized = false;
    };

    DirectSolver::DirectSolver(std::string_view method, const MatrixCSR<double>& A)
        : impl_(std::make_unique<Impl>(method, A))
    {
    }

    DirectSolver::~DirectSolver() = default;

    void DirectSolver::factorize(std::span<const double> values)
    {
        impl_->factorized = false;
        if (values.size() != impl_->entries)
            throw std::runtime_error("The values do not match the analyzed sparsity.");
        spdlog::debug("{} numerical factorization", impl_->name);
        std::visit([&](auto& solver) {
            if constexpr (not std::is_same_v<std::decay_t<decltype(solver)>, std::monostate>)
                solver.factorize(values);
        }, impl_->backend);
        impl_->factorized = true;
    }

    void DirectSolver::solve(Vector<double>& x, const Vector<double>& b) const
    {
        if (not impl_->factorized)
            throw std::runtime_error("The matrix has not been factorized.");
        if (x.array().size() != impl_->size or b.array().size() != impl_->size)
            throw std::runtime_error("The vectors do not match the analyzed matrix.");
        std::visit([&](auto& solver) {
            if constexpr (not std::is_same_v<std::decay_t<decltype(solver)>, std::monostate>)
                solver.solve(x, b);
        }, impl_->backend);
    }

} // namespace hellofem::la
