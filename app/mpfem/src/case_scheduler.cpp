// hellofem::app — case-level solver scheduler implementation
// SPDX-License-Identifier: MIT

#include "case_scheduler.h"

#include "defaults.h"
#include "mesh/utils.h"
#include "spdlog/spdlog.h"
#include "units.h"

#include <atstep/stepper.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <span>
#include <stdexcept>
#include <utility>

namespace hellofem::app {

    atstep::Settings study_time_settings(const ModelScript& model)
    {
        atstep::Settings settings;
        settings.error.relative = model.study.tolerance
            ? *model.study.tolerance
            : study_time_tolerance(model.physics);
        settings.error.absolute
            = {atstep::AbsoluteTolerance::Kind::manual, solver_absolute_tolerance};
        std::get<atstep::AdaptiveSteps>(settings.steps).max_order = 2;
        return settings;
    }

    atstep::TimeStepper<std::vector<double>>::Norm study_error_norm(
        const atstep::ErrorTest& error_test, std::size_t stepped, std::size_t fields)
    {
        using State = std::vector<double>;
        const auto field_norm = atstep::TimeStepper<State>::default_norm(error_test);
        const double stepped_fields = static_cast<double>(stepped);
        const double study_fields = static_cast<double>(fields);
        return [field_norm, stepped_fields, study_fields](const State& error,
                   const State& accepted, const State& returned,
                   std::size_t steps) {
            return field_norm(error, accepted, returned, steps)
                * std::sqrt(stepped_fields / study_fields);
        };
    }

    CaseScheduler::CaseScheduler(ModelScript model, LoadedMesh mesh,
        std::optional<atstep::Settings> time)
        : time_(std::move(time))
        , ctx_(std::move(model), std::move(mesh))
    {
        // One field per physics interface of the model, in the model's own
        // order: that order is the solve order of a level.
        for (const Physics& physics : ctx_.model().physics) {
            const FieldKind* kind = field_kind(physics.type);
            if (not kind)
                throw std::runtime_error(
                    "CaseScheduler: the physics '" + physics.type
                    + "' has no registered field");
            fields_.push_back(kind->create(physics, ctx_));
        }

        // Couplings pair two physics of the model, so they are bound once
        // every field has published its solution.
        for (const auto& field : fields_)
            field->bind_couplings(ctx_);

        // The variables the model's Data export writes, in its own order. An
        // expression no field provides is refused here: written as a column
        // of zeros it would read as a solved field that is uniformly zero.
        for (const std::string& name : ctx_.model().export_config.expressions) {
            const Variable* found = variable(name);
            if (not found)
                throw std::runtime_error(
                    "CaseScheduler: no field exports the expression '" + name
                    + "'");
            columns_.push_back(found);
        }

        resolve_vertices();
    }

    void CaseScheduler::resolve_vertices()
    {
        auto [vc, vshape] = mesh::compute_vertex_coords(*mesh().mesh);
        const std::size_t nv = vshape[1];

        // The vertex coordinates are component-major; the evaluator wants
        // point-major rows.
        vertex_points_.resize(nv * 3);
        for (std::size_t i = 0; i < nv; ++i)
            for (int q = 0; q < 3; ++q)
                vertex_points_[i * 3 + static_cast<std::size_t>(q)]
                    = vc[q * nv + i];

        const int tdim = mesh().mesh->topology()->dim();
        auto c_to_v = mesh().mesh->topology()->connectivity(tdim, 0);
        vertex_cells_.assign(nv, -1);
        for (std::int32_t c = 0;
            c < static_cast<std::int32_t>(c_to_v->num_nodes()); ++c)
            for (auto v : c_to_v->links(c))
                if (vertex_cells_[static_cast<std::size_t>(v)] < 0)
                    vertex_cells_[static_cast<std::size_t>(v)] = c;
    }

    void CaseScheduler::run()
    {
        const auto& study = model().study;
        const auto& times = study.times;
        if (study.transient and times.size() < 2)
            throw std::runtime_error(
                "CaseScheduler: a transient study needs at least two output times");

        snapshots_.clear();
        const double t0 = times.empty() ? 0.0 : times.front();
        for (const auto& field : fields_)
            field->initialize(t0);
        if (study.transient) {
            run_transient(times);
            return;
        }

        for (const auto& field : fields_)
            field->solve_level(t0);
        record(t0);
    }

    void CaseScheduler::run_transient(const std::vector<double>& times)
    {
        using State = std::vector<double>;

        atstep::Settings settings = time_.value_or(study_time_settings(model()));

        std::vector<TimeDependentField*> differential;
        std::vector<PhysicsField*> algebraic;
        State initial;
        for (const auto& field : fields_) {
            if (auto* solver = field->transient_solver()) {
                differential.push_back(solver);
                const auto& values = solver->solution()->x()->array();
                initial.insert(initial.end(), values.begin(), values.end());
            }
            else
                algebraic.push_back(field.get());
        }

        if (settings.error.variables.empty() and differential.size() > 1)
            for (const auto* solver : differential)
                settings.error.variables.push_back({solver->solution()->x()->array().size()});

        const auto load_state = [&](std::span<const double> state) {
            for (const auto* solver : differential) {
                auto& values = solver->solution()->x()->array();
                std::ranges::copy(state.first(values.size()), values.begin());
                state = state.subspan(values.size());
            }
        };
        const auto solve_algebraic = [&](double time) {
            for (auto* field : algebraic)
                field->solve_level(time);
        };

        atstep::TimeStepper<State> stepper(settings, [&](const atstep::StepRequest<State>& request, State& state) {
                // Every attempt starts from the stepper's predictor. Algebraic
                // couplings see that predictor at the trial time.
                load_state(state);
                solve_algebraic(request.time);

                auto unknown = std::span(state);
                auto history = std::span(request.derivative_history());
                for (auto* solver : differential) {
                    auto& values = solver->solution()->x()->array();
                    const auto size = values.size();
                    if (not solver->solve_step(
                            {request.time, request.derivative_weight(), history.first(size)}))
                        return false;
                    std::ranges::copy(values, unknown.begin());
                    unknown = unknown.subspan(size);
                    history = history.subspan(size);
                }
                return true; }, study_error_norm(settings.error, differential.size(), fields_.size()));

        atstep::RunHooks<State> hooks;
        hooks.on_store = [&](double time, const State& state, bool) {
            load_state(state);
            solve_algebraic(time);
            record(time);
        };
        spdlog::info("transient: {} output times, relative tolerance {}",
            times.size(), settings.error.relative);
        stepper.start(times.front(), initial, times.back());
        const auto report = stepper.run(times, std::move(hooks));
        spdlog::info("transient: {} accepted steps ({} rejected, {} failed solves)",
            report.steps, report.rejected, report.failed_solves);
    }

    // -------------------------------------------------------------------------
    // Result export
    // -------------------------------------------------------------------------

    const Variable* CaseScheduler::variable(std::string_view name) const
    {
        for (const auto& field : fields_)
            for (const Variable& variable : field->variables())
                if (variable.name == name)
                    return &variable;
        return nullptr;
    }

    std::vector<double> CaseScheduler::evaluate_columns() const
    {
        const std::size_t nv = vertex_cells_.size();
        const std::size_t nk = columns_.size();
        std::vector<double> columns(nv * nk, 0.0);

        std::vector<double> values(nv);
        for (std::size_t k = 0; k < nk; ++k) {
            columns_[k]->eval(vertex_points_, vertex_cells_, values);
            for (std::size_t i = 0; i < nv; ++i)
                columns[i * nk + k] = values[i];
        }
        return columns;
    }

    void CaseScheduler::record(double t)
    {
        Snapshot snapshot;
        snapshot.time = t;
        snapshot.columns = evaluate_columns();
        snapshots_.push_back(std::move(snapshot));
    }

    void CaseScheduler::export_result(const std::string& path) const
    {
        const std::size_t nv = vertex_cells_.size();
        const std::size_t nk = columns_.size();
        const std::size_t nt = snapshots_.size();
        if (nt == 0)
            throw std::runtime_error("CaseScheduler: no result to export");
        const bool per_time = model().study.transient;

        std::ofstream out(path);
        if (!out)
            throw std::runtime_error("cannot open " + path);
        out << std::setprecision(17);
        out << "% Model:              " << model().name << ".mph\n";
        out << "% Version:            COMSOL 6.2.0.290\n";
        out << "% Dimension:          3\n";
        out << "% Nodes:              " << nv << "\n";
        out << "% Expressions:        " << nk * nt << "\n";
        out << "% Description:        ";
        for (std::size_t k = 0; k < nk; ++k)
            out << (k ? ", " : "") << columns_[k]->name;
        out << "% Length unit:        " << model().length_unit << "\n";
        out << "% x                       y                        z                        ";
        for (const Snapshot& snapshot : snapshots_)
            for (std::size_t k = 0; k < nk; ++k) {
                out << columns_[k]->name << " " << columns_[k]->unit;
                if (per_time)
                    out << " @ t=" << snapshot.time;
                out << "  ";
            }
        out << "\n";
        for (std::size_t i = 0; i < nv; ++i) {
            // The coordinates go out in the model's geometry length unit,
            // which is what COMSOL's own data export writes.
            out << from_si(vertex_points_[3 * i], model().length_unit) << "  "
                << from_si(vertex_points_[3 * i + 1], model().length_unit) << "  "
                << from_si(vertex_points_[3 * i + 2], model().length_unit);
            for (const Snapshot& snapshot : snapshots_)
                for (std::size_t k = 0; k < nk; ++k)
                    out << "  " << snapshot.columns[i * nk + k];
            out << "\n";
        }
    }

} // namespace hellofem::app
