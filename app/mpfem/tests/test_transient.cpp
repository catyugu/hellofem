// hellofem::app — time stepping and nonlinear iteration tests
// SPDX-License-Identifier: MIT

#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "fixture.h"
#include "heat.h"

#include <atstep/stepper.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace la = hellofem::la;

using Catch::Approx;
using namespace hellofem::app;

namespace {

    std::unordered_map<std::string, double> no_params()
    {
        return {};
    }

    /// A manufactured time-dependent heat problem: the heat equation with
    /// k = rho cp = 1 and a solution that is uniform in space, `T(x,t) =
    /// exact(t)`, driven by its time derivative as the source and held on
    /// both x faces. The spatial discretization is exact, so the error the
    /// levels carry is the time scheme's alone.
    struct Manufactured {
        std::string exact; // the solution, as a model expression in t
        std::string derivative; // its time derivative, the source
        std::function<double(double)> value; // the same solution in C++
        /// Its value at t = 0, which the initial state must carry: a solution
        /// that does not start where its boundary data does is an inconsistent
        /// initial condition, and the first step would jump to the boundary
        /// instead of following the solution.
        std::string initial = "0";
    };

    /// The cubic solution T = t^3, whose source is 3 t^2.
    Manufactured cubic_problem()
    {
        return Manufactured {"t*t*t", "3*t*t", [](double t) { return t * t * t; }};
    }

    /// The solver of `problem`, at its initial state of t = 0.
    std::shared_ptr<HeatTransferSolver> manufactured_solver(const Manufactured& problem)
    {
        auto box = test::make_box_fixture({0, 0, 0}, {1, 0.2, 0.2}, {4, 1, 1});
        auto solver = std::make_shared<HeatTransferSolver>(
            box.mesh, box.boundary, box.cells, 1);
        solver->set_conductivity(test::constant_property(box.mesh, box.cells, 1.0));
        solver->set_thermal_mass(test::constant_property(box.mesh, box.cells, 1.0));
        auto source = std::make_shared<DomainProperty>(box.mesh, box.cells,
            no_params());
        source->set_expression(1, problem.derivative);
        solver->add_source({1}, source);
        solver->add_temperature_bc(1, ScalarExpression(problem.exact));
        solver->add_temperature_bc(2, ScalarExpression(problem.exact));
        solver->set_initial_temperature(ScalarExpression(problem.initial));
        solver->apply_initial_condition(0.0);
        return solver;
    }

    using State = std::vector<double>;

    atstep::RunReport integrate_heat(HeatTransferSolver& solver,
        const atstep::Settings& settings, double end, atstep::RunHooks<State> hooks = {})
    {
        auto& field = solver.solution()->x()->array();
        atstep::TimeStepper<State> stepper(settings,
            [&](const atstep::StepRequest<State>& request, State& state) {
                field = state;
                if (not solver.solve_step(
                        {request.time, request.derivative_weight(), request.derivative_history()}))
                    return false;
                state = field;
                return true;
            });
        stepper.start(0.0, field, end);
        return stepper.run(std::vector<double> {0.0, end}, std::move(hooks));
    }

    struct RunResult {
        double worst_error = 0.0;
        int steps = 0;
        int rejected = 0;
    };

    RunResult run_heat(const Manufactured& problem, const atstep::Settings& settings,
        double end)
    {
        auto solver = manufactured_solver(problem);
        RunResult result;
        atstep::RunHooks<State> hooks;
        hooks.on_step = [&](const atstep::StepRecord& step, const State& state) {
            const double exact = problem.value(step.time);
            for (double value : state)
                result.worst_error = std::max(result.worst_error, std::abs(value - exact));
        };
        const auto report = integrate_heat(*solver, settings, end, std::move(hooks));
        result.steps = report.steps;
        result.rejected = report.rejected;
        return result;
    }

    RunResult run_uniform(const Manufactured& problem, double dt, double end, int order = 2)
    {
        atstep::Settings settings;
        settings.initialization = atstep::Initialization::off;
        settings.steps = atstep::ManualSteps {
            .step = dt, .order = order, .startup_fraction = 1.0, .interpolate_end_time = false};
        return run_heat(problem, settings, end);
    }

    RunResult run_adaptive(const Manufactured& problem, double tolerance, double end,
        double absolute_factor = 0.1)
    {
        atstep::Settings settings;
        std::get<atstep::AdaptiveSteps>(settings.steps).max_order = 2;
        settings.error.relative = tolerance;
        settings.error.absolute.value = absolute_factor;
        return run_heat(problem, settings, end);
    }

    /// Observed order of accuracy between two successive refinements.
    double observed_order(double coarse, double fine)
    {
        return std::log2(coarse / fine);
    }

    /// Steady nonlinear rod: -d/dx(k(T) dT/dx) = 0 with a linear k(T) law.
    struct NonlinearRod {
        test::BoxFixture box;
        std::shared_ptr<HeatTransferSolver> solver;

        explicit NonlinearRod(double alpha = -0.001)
        {
            box = test::make_box_fixture({0, 0, 0}, {1, 0.2, 0.2}, {8, 1, 1});
            solver = std::make_shared<HeatTransferSolver>(
                box.mesh, box.boundary, box.cells, 1);
            auto k = std::make_shared<DomainProperty>(box.mesh, box.cells,
                std::unordered_map<std::string, double> {
                    {"k0", 45.0}, {"alpha_k", alpha}, {"Tref", 293.15}});
            k->bind_field("T", solver->solution());
            k->set_expression(1, "k0*(1+alpha_k*(T-Tref))");
            solver->set_conductivity(k);
            solver->add_temperature_bc(1, ScalarExpression(293.15));
            solver->add_temperature_bc(2, ScalarExpression(373.15));
        }

        int solve() { return solver->solve_steady(0.0); }
    };

} // namespace

TEST_CASE("Transient heat: time scheme order on a manufactured solution", "[app][transient]")
{
    // The time discretization error is measured alone (the manufactured
    // solution is spatially uniform). Backward Euler is first order and BDF2
    // second order; the BDF2 start-up step is first order but its local error
    // is one order higher, so the global order stays two.
    const double t_end = 1.0;
    const std::vector<double> steps {0.05, 0.025, 0.0125};
    struct Use {
        int order;
        double expected;
    };
    for (const Use& use : std::vector<Use> {{1, 1.0}, {2, 2.0}}) {
        std::vector<double> errors;
        for (double dt : steps)
            errors.push_back(run_uniform(cubic_problem(), dt, t_end, use.order).worst_error);
        const double p1 = observed_order(errors[0], errors[1]);
        const double p2 = observed_order(errors[1], errors[2]);
        INFO("order " << use.order << ": errors = " << errors[0] << ", "
                      << errors[1] << ", " << errors[2] << " -> orders "
                      << p1 << ", " << p2 << " (expected " << use.expected
                      << ")");
        REQUIRE(errors[0] > 0.0);
        REQUIRE(p1 > use.expected - 0.25);
        REQUIRE(p2 > use.expected - 0.25);
    }
}

TEST_CASE("Transient heat: the adaptive controller earns its accuracy per step",
    "[app][transient]")
{
    // A solution that rises out of nothing within the first 0.02 s and is
    // flat after that, T = t / (t + tau): the steps a uniform scheme has to
    // spend everywhere to resolve the rise are the ones the controller can
    // spend on the rise alone. The solution is uniform in space, so what is
    // compared is the time discretization and nothing else.
    const double tau = 0.02, t_end = 1.0;
    const Manufactured problem {
        "t/(t+" + std::to_string(tau) + ")",
        std::to_string(tau) + "/((t+" + std::to_string(tau) + ")*(t+"
            + std::to_string(tau) + "))",
        [tau](double t) { return t / (t + tau); }};

    const RunResult adaptive = run_adaptive(problem, 1e-3, t_end);
    REQUIRE(adaptive.steps > 0);
    // The tolerance bounds the error of a step, so the worst error over the
    // levels is of the size of the tolerance — a small multiple of it, the
    // local errors accumulating over the levels — and not a fraction of it.
    INFO("adaptive: " << adaptive.steps << " steps (" << adaptive.rejected
                      << " rejected), worst error " << adaptive.worst_error);
    REQUIRE(adaptive.worst_error < 1e-2);
    REQUIRE(adaptive.worst_error > 1e-5);

    // The same number of steps spent uniformly is less accurate, and the same
    // accuracy spent uniformly costs more steps. Both are the point of
    // selecting the step at all.
    const RunResult same_cost
        = run_uniform(problem, t_end / adaptive.steps, t_end);
    INFO("uniform over " << same_cost.steps << " steps: worst error "
                         << same_cost.worst_error);
    REQUIRE(same_cost.steps <= adaptive.steps + 1);
    REQUIRE(adaptive.worst_error < same_cost.worst_error);

    int cheapest = 0;
    for (const int count : {20, 40, 80, 160, 320, 640, 1280, 2560}) {
        const RunResult run = run_uniform(problem, t_end / count, t_end);
        if (run.worst_error <= adaptive.worst_error) {
            cheapest = run.steps;
            break;
        }
    }
    INFO("the cheapest uniform run as accurate as the adaptive one takes "
        << cheapest << " steps");
    REQUIRE(cheapest > 0);
    REQUIRE(cheapest > adaptive.steps);
}

TEST_CASE("Transient heat: the absolute tolerance keeps a decaying solution moving",
    "[app][transient]")
{
    // T = (1 - t)^3 decays to zero with a vanishing derivative, so towards the
    // end of the run a purely relative criterion has no magnitude left to
    // stand on and would shrink the step to follow the value down. The
    // reference's absolute tolerance `A = R * absolute_factor` is what the
    // weight of a dof with a vanishing value is set from, so the step stays
    // the one the accuracy asks for instead of the one a vanishing value
    // would. Measured below: the factor is what the step count follows.
    const double t_end = 1.0;
    const Manufactured problem {
        "(1-t)*(1-t)*(1-t)", "-3*(1-t)*(1-t)",
        [](double t) { return (1.0 - t) * (1.0 - t) * (1.0 - t); }, "1"};

    const RunResult run = run_adaptive(problem, 1e-3, t_end);
    INFO("decay to zero: " << run.steps << " steps (" << run.rejected
                           << " rejected), worst error " << run.worst_error);
    REQUIRE(run.steps > 0);
    REQUIRE(run.worst_error < 1e-2);

    // A larger absolute tolerance is a larger floor under the weight, so the
    // same run takes fewer steps; the smaller one it is, the closer the
    // criterion is to a purely relative one.
    const RunResult loose = run_adaptive(problem, 1e-3, t_end, 1.0);
    INFO("with an absolute factor of 1: " << loose.steps << " steps");
    REQUIRE(loose.steps < run.steps);
}

TEST_CASE("Transient heat: the initial value is taken at the study's start time",
    "[app][transient]")
{
    // A study whose output times start at t0 > 0 evaluates the model's
    // initial-value expression there, not at zero: a T that follows `t`
    // starts where the study does, and that state is what the scheme reads
    // as the history of its first step.
    auto box = test::make_box_fixture({0, 0, 0}, {1, 0.2, 0.2}, {4, 1, 1});
    auto solver = std::make_shared<HeatTransferSolver>(
        box.mesh, box.boundary, box.cells, 1);
    solver->set_conductivity(test::constant_property(box.mesh, box.cells, 1.0));
    solver->set_thermal_mass(test::constant_property(box.mesh, box.cells, 1.0));
    solver->set_initial_temperature(ScalarExpression("t/2"));

    solver->apply_initial_condition(2.0);

    double worst = 0.0;
    for (double value : solver->solution()->x()->array())
        worst = std::max(worst, std::abs(value - 1.0));
    INFO("initial state deviation from t0 / 2 = " << worst);
    REQUIRE(worst == Approx(0.0).margin(1e-12));
}

TEST_CASE("Transient heat: a solution-independent nonlinear law matches the linear one",
    "[app][transient]")
{
    // k(T) = k0 with alpha_k = 0 is the constant property, whether or not the
    // expression reads the field; the two must reproduce each other.
    auto box = test::make_box_fixture({0, 0, 0}, {1, 0.2, 0.2}, {4, 1, 1});
    auto run = [&](bool field_dependent) {
        auto solver = std::make_shared<HeatTransferSolver>(
            box.mesh, box.boundary, box.cells, 1);
        auto k = std::make_shared<DomainProperty>(box.mesh, box.cells,
            std::unordered_map<std::string, double> {
                {"k0", 1.0}, {"alpha_k", 0.0}, {"Tref", 0.0}});
        if (field_dependent) {
            k->bind_field("T", solver->solution());
            k->set_expression(1, "k0*(1+alpha_k*(T-Tref))");
        }
        else
            k->set_expression(1, "k0");
        solver->set_conductivity(k);
        solver->set_thermal_mass(test::constant_property(box.mesh, box.cells, 1.0));
        auto source = std::make_shared<DomainProperty>(box.mesh, box.cells,
            no_params());
        source->set_expression(1, "3*t*t");
        solver->add_source({1}, source);
        solver->add_temperature_bc(1, ScalarExpression("t*t*t"));
        solver->add_temperature_bc(2, ScalarExpression("t*t*t"));
        solver->set_initial_temperature(ScalarExpression(0.0));
        solver->apply_initial_condition(0.0);

        atstep::Settings settings;
        settings.steps = atstep::ManualSteps {.step = 0.05, .interpolate_end_time = false};
        integrate_heat(*solver, settings, 1.0);
        return solver;
    };

    auto linear = run(false);
    auto nonlinear = run(true);
    double max_diff = 0;
    for (std::size_t i = 0; i < linear->solution()->x()->array().size(); ++i)
        max_diff = std::max(max_diff,
            std::abs(linear->solution()->x()->array()[i]
                - nonlinear->solution()->x()->array()[i]));
    INFO("linear vs nonlinear max difference = " << max_diff);
    REQUIRE(max_diff < 1e-6);
}

TEST_CASE("Nonlinear iteration: a warm start from the previous solution converges at once",
    "[app][transient]")
{
    // An already converged state needs no iteration, while a cold start
    // needs several.
    NonlinearRod rod(-0.005);
    const int cold = rod.solve();
    const la::Vector<double> converged = *rod.solver->solution()->x();
    const int warm = rod.solve();
    double drift = 0;
    for (std::size_t i = 0; i < converged.array().size(); ++i)
        drift = std::max(drift,
            std::abs(converged.array()[i]
                - rod.solver->solution()->x()->array()[i]));
    INFO("cold = " << cold << " iterations, warm = " << warm
                   << " iterations, drift = " << drift);
    REQUIRE(cold >= 3);
    REQUIRE(warm <= 2);
    // The solve leaves an already converged state alone to within the
    // nonlinear tolerance (a residual test, hence the loose bound).
    REQUIRE(drift < 1e-5);

    // The solution is the analytic profile of the nonlinear rod.
    const double alpha = -0.005, t_ref = 293.15;
    const double t0 = 293.15, t1 = 373.15;
    auto u = [&](double T) {
        return (T - t_ref) + 0.5 * alpha * (T - t_ref) * (T - t_ref);
    };
    auto exact = [&](double x) {
        const double target = u(t0) + (u(t1) - u(t0)) * x;
        return t_ref + (-1.0 + std::sqrt(1.0 + 2.0 * alpha * target)) / alpha;
    };
    const auto coords
        = rod.solver->solution()->function_space()->tabulate_dof_coordinates(
            false);
    double max_err = 0;
    for (std::int32_t d = 0;
        d < rod.solver->solution()->function_space()->dofmap()->index_map->size_local();
        ++d)
        max_err = std::max(max_err,
            std::abs(rod.solver->solution()->x()->array()[static_cast<std::size_t>(d)]
                - exact(coords[3 * d])));
    INFO("analytic nonlinear rod max error = " << max_err);
    REQUIRE(max_err < 1e-2);
}
