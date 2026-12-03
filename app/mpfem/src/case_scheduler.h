// hellofem::app — case-level solver scheduler
// SPDX-License-Identifier: MIT
#pragma once

#include "case_context.h"
#include "mesh_loader.h"
#include "model_script.h"
#include "physics_field.h"

#include <atstep/stepper.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace hellofem::app {

    /// The time settings of a model's transient study: the study step's own
    /// relative tolerance where `usertol` turns the physics control off, the
    /// tightest of its physics interfaces' values otherwise (`defaults.h`),
    /// COMSOL's absolute tolerance, and the heat study's maximum BDF order of
    /// two.
    atstep::Settings study_time_settings(const ModelScript& model);

    /// The error norm of a transient study over `fields` physics interfaces,
    /// `stepped` of which the study advances.
    ///
    /// COMSOL's norm is `(1/M) sum_j (1/N_j) sum_i (e_i/W_i)^2` over the M
    /// dependent variables of the study, one per physics interface: a field
    /// enters it as its own mean square divided by the study's field count, so
    /// a field of many degrees of freedom does not outvote one of few. A field
    /// the study does not advance — an algebraic one, solved at every level —
    /// carries no truncation error of its own, and still divides the norm. The
    /// stepper sees the fields that advance alone, so its norm is
    /// `sqrt(fields / stepped)` times the study's.
    ///
    /// The count decides whether a step is held where the reference doubles
    /// it: measured on EcTSmBusbarTransient, a norm over the advancing field
    /// alone holds the step at 9.6 s, and the trajectory that follows lands
    /// two of the case's 63 columns outside its tolerance.
    /// @param[in] error The study's tolerance, whose variables partition the
    ///   state into the `stepped` fields, in state order.
    /// @param[in] stepped The fields the study advances.
    /// @param[in] fields The physics interfaces of the study.
    atstep::TimeStepper<std::vector<double>>::Norm study_error_norm(
        const atstep::ErrorTest& error, std::size_t stepped, std::size_t fields);

    /// Builds the model's registered physics fields, runs the study and
    /// exports the results in COMSOL's Data format.
    class CaseScheduler {
    public:
        /// When time settings are omitted, use the study's relative tolerance
        /// (or its physics defaults) and the heat study's maximum BDF order of two.
        CaseScheduler(ModelScript model, LoadedMesh mesh,
            std::optional<atstep::Settings> time = std::nullopt);

        /// Run the study.
        void run();

        /// Write a COMSOL-style Data export: one column per model
        /// expression, and one column group per stored time level for a
        /// transient study.
        void export_result(const std::string& path) const;

    private:
        /// The model and the mesh of the run, which the context owns.
        const ModelScript& model() const { return ctx_.model(); }
        const LoadedMesh& mesh() const { return ctx_.mesh(); }

        /// The variable the model's export expression `name` refers to, or
        /// nullptr when no field exports it.
        const Variable* variable(std::string_view name) const;

        /// The cell every mesh vertex is read on (a vertex is a dof of each
        /// cell around it, so any one of them reads the same value), with
        /// the vertex coordinates in the point-major layout `Variable::eval`
        /// takes. Both are fixed for the whole run.
        void resolve_vertices();

        void run_transient(const std::vector<double>& times);

        // --- result export ---
        struct Snapshot {
            double time = 0.0;
            std::vector<double> columns; // expression-major, per vertex
        };
        std::vector<double> evaluate_columns() const;

        void record(double t);

        std::optional<atstep::Settings> time_;
        CaseContext ctx_;

        std::vector<std::unique_ptr<PhysicsField>> fields_;
        std::vector<Snapshot> snapshots_;

        // Export points: the vertex coordinates, and the cell each of them
        // is read on.
        std::vector<double> vertex_points_;
        std::vector<std::int32_t> vertex_cells_;

        // The variables the model's Data export writes, in the model's own
        // order (resolved once: an expression no field provides is refused).
        std::vector<const Variable*> columns_;
    };

} // namespace hellofem::app
