#include <polyfem/varforms/VarFormFactory.hpp>

#include <polyfem/utils/JSONUtils.hpp>
#include <polyfem/varforms/BilaplacianVarForm.hpp>
#include <polyfem/varforms/FluidVarForm.hpp>
#include <polyfem/varforms/IncompressibleElasticVarForm.hpp>
#include <polyfem/varforms/LinearElasticVarForm.hpp>
#include <polyfem/varforms/NonlinearElasticVarForm.hpp>
#include <polyfem/varforms/NavierStokesFSIVarForm.hpp>
#include <polyfem/varforms/OperatorSplittingVarForm.hpp>
#include <polyfem/varforms/ScalarVarForm.hpp>
#include <polyfem/varforms/ThermoElasticVarForm.hpp>
#include <polyfem/varforms/GrowthElasticVarForm.hpp>
#include <polyfem/varforms/diff/DifferentiableLinearElasticVarForm.hpp>
#include <polyfem/varforms/diff/DifferentiableNonlinearElasticVarForm.hpp>
#include <polyfem/varforms/diff/DifferentiableScalarVarForm.hpp>

#include <polyfem/utils/Logger.hpp>

namespace polyfem::varform
{
	namespace
	{
		bool is_scalar_formulation(const std::string &formulation)
		{
			return formulation == "Helmholtz"
				   || formulation == "Laplacian"
				   || formulation == "Electrostatics";
		}

		bool is_linear_elastic_formulation(const std::string &formulation)
		{
			return formulation == "LinearElasticity"
				   || formulation == "HookeLinearElasticity";
		}

		bool is_nonlinear_elastic_formulation(const std::string &formulation)
		{
			return formulation == "SaintVenant"
				   || formulation == "NeoHookean"
				   || formulation == "IsochoricNeoHookean"
				   || formulation == "MooneyRivlin"
				   || formulation == "MooneyRivlin3Param"
				   || formulation == "MooneyRivlin3ParamSymbolic"
				   || formulation == "MultiModels"
				   || formulation == "MaterialSum"
				   || formulation == "UnconstrainedOgden"
				   || formulation == "IncompressibleOgden"
				   || formulation == "VolumePenalty"
				   || formulation == "InversionBarrier"
				   || formulation == "HGOFiber"
				   || formulation == "HGODispersion"
				   || formulation == "ActiveFiber"
				   || formulation == "AMIPS"
				   || formulation == "JensenAMIPS"
				   || formulation == "JensenIsometric"
				   || formulation == "FixedCorotational";
		}

		bool is_elastic_formulation(const std::string &formulation)
		{
			return is_linear_elastic_formulation(formulation)
				   || is_nonlinear_elastic_formulation(formulation);
		}

		bool has_non_empty_entries(const json &args, const json::json_pointer &path)
		{
			return args.contains(path) && !args.at(path).empty();
		}

		bool has_two_mesh_fsi_material(const json &args)
		{
			if (!args.contains("materials") || args["materials"].is_null())
				return false;

			const auto has_solid_fields = [](const json &material) {
				return material.contains("fluid_geometry_id")
					   && material.contains("solid_geometry_id")
					   && material.contains("displacement_space_id")
					   && material.contains("solid_material");
			};

			const json &materials = args["materials"];
			if (!materials.is_array())
				return has_solid_fields(materials);
			if (materials.empty())
				return false;

			for (const json &material : materials)
				if (!has_solid_fields(material))
					return false;
			return true;
		}

		/// Transient options that only the nonlinear elastic forms have
		bool needs_nonlinear_transient_form(const json &args)
		{
			if (!args.contains("time") || args["time"].is_null())
				return false;
			if (args.value("/time/quasistatic"_json_pointer, false)
				|| has_non_empty_entries(args, "/solver/rayleigh_damping"_json_pointer))
				return true;

			// One viscosity is enough for damping. It can also be an expression, a file or a value with a unit.
			const auto has_viscosity = [](const json &material, const std::string &name) {
				return material.contains(name) && !(material[name].is_number() && material[name].get<double>() == 0);
			};
			if (args.contains("materials"))
				for (const json &material : utils::json_as_array(args["materials"]))
					if (has_viscosity(material, "phi") || has_viscosity(material, "psi"))
						return true;
			return false;
		}
	} // namespace

	bool VarFormFactory::supports(
		const std::string &formulation,
		const json &args,
		const bool is_optimization)
	{
		return unsupported_reason(formulation, args, is_optimization).empty();
	}

	std::string VarFormFactory::unsupported_reason(
		const std::string &formulation,
		const json &args,
		const bool is_optimization)
	{
		if (args.value("/space/remesh/enabled"_json_pointer, false))
			return "space.remesh is not available";

		const bool homogenization = args.contains("/constraints/macro_displacement_gradient"_json_pointer);
		const bool has_contact = args.value("/contact/enabled"_json_pointer, false);
		const bool has_periodic_constraints =
			has_non_empty_entries(args, "/boundary_conditions/periodic"_json_pointer);
		if (args.value("/contact/periodic"_json_pointer, false)
			&& (!homogenization || !has_contact || !has_periodic_constraints))
			return "contact.periodic needs contact.enabled, constraints.macro_displacement_gradient and boundary_conditions.periodic";

		const bool has_time = args.contains("time") && !args["time"].is_null();
		if (homogenization && !is_elastic_formulation(formulation))
			return "constraints.macro_displacement_gradient needs an elastic material";
		if (homogenization && has_time)
		{
			if (is_optimization)
				return "constraints.macro_displacement_gradient cannot be used with time in an optimization";
			if (!args.value("/time/quasistatic"_json_pointer, false))
				return "constraints.macro_displacement_gradient with time needs time.quasistatic";
		}

		const bool has_file_constraints =
			has_non_empty_entries(args, "/constraints/hard"_json_pointer)
			|| has_non_empty_entries(args, "/constraints/soft"_json_pointer);
		const json zero_mean = args.contains("/constraints/zero_mean"_json_pointer)
								   ? args.at("/constraints/zero_mean"_json_pointer)
								   : json(false);
		const bool has_zero_mean_constraints =
			(zero_mean.is_boolean() && zero_mean.get<bool>())
			|| (zero_mean.is_array() && !zero_mean.empty());

		const std::string optimization = is_optimization ? "it cannot be used in an optimization" : "";
		const std::string no_time = has_time ? "" : "it needs the time parameters";
		const std::string contact = has_contact ? "contact is not supported" : "";
		const std::string file_constraints = has_file_constraints ? "constraints.hard and constraints.soft are not supported" : "";
		const std::string constraints = has_file_constraints        ? file_constraints
										: has_periodic_constraints  ? "boundary_conditions.periodic is not supported"
										: has_zero_mean_constraints ? "constraints.zero_mean is not supported"
																	: "";
		const auto first = [](const std::initializer_list<std::string> &reasons) {
			for (const std::string &reason : reasons)
				if (!reason.empty())
					return reason;
			return std::string();
		};

		if (formulation == "ThermoElasticity" || formulation == "GrowthElasticity")
			return first({optimization, constraints});
		if (formulation == "Stokes" || formulation == "NavierStokes"
			|| formulation == "IncompressibleLinearElasticity" || formulation == "Bilaplacian")
			return first({optimization, contact, constraints});
		if (formulation == "NavierStokesFSI")
			return first({optimization, no_time, has_two_mesh_fsi_material(args) ? "" : contact, constraints});
		if (formulation == "OperatorSplitting")
			return first({optimization, no_time, contact, constraints});
		if (is_scalar_formulation(formulation))
			return first({contact, file_constraints});

		return is_elastic_formulation(formulation) ? "" : "the formulation is unknown";
	}

	void VarFormFactory::check_options(const std::string &formulation, json &args)
	{
		const bool operator_splitting = formulation == "OperatorSplitting";
		const bool fsi = formulation == "NavierStokesFSI";
		const bool several_fields = formulation == "ThermoElasticity" || formulation == "GrowthElasticity";

		if ((operator_splitting || fsi) && args.value("/solver/advanced/lump_mass_matrix"_json_pointer, false))
			logger().warn("solver.advanced.lump_mass_matrix has no effect on the fluid of {}.", formulation);

		if (!args.contains("time") || args["time"].is_null())
			return;

		const bool has_inertia = several_fields || is_elastic_formulation(formulation) || (fsi && has_two_mesh_fsi_material(args));
		if (!has_inertia && args.value("/time/quasistatic"_json_pointer, false))
			logger().warn("time.quasistatic only removes the inertia of elastic problems, it is ignored for {}.", formulation);

		if (!args["time"].contains("integrator"))
			return;
		if (args["time"]["integrator"].is_array() && !several_fields && !fsi)
		{
			const json integrators = args["time"]["integrator"];
			if (integrators.size() != 1)
				log_and_throw_error(
					"time.integrator has {} entries, but {} uses a single time integrator.", integrators.size(), formulation);
			args["time"]["integrator"] = integrators.front();
		}
		if (operator_splitting)
		{
			const json &integrator = args["time"]["integrator"];
			if ((integrator.is_object() ? integrator["type"] : integrator) != "ImplicitEuler")
				logger().warn("time.integrator is ignored, OperatorSplitting always uses a first order scheme.");
		}
	}

	std::shared_ptr<VarForm> VarFormFactory::create(
		const std::string &formulation,
		const json &args,
		const io::ResourceIO &resources,
		const bool is_optimization)
	{
		if (!supports(formulation, args, is_optimization))
			return nullptr;

		if (formulation == "ThermoElasticity")
			return std::make_shared<ThermoElasticVarForm>(resources);
		if (formulation == "GrowthElasticity")
			return std::make_shared<GrowthElasticVarForm>(resources);
		if (formulation == "Stokes")
			return std::make_shared<StokesVarForm>(resources);
		if (formulation == "NavierStokes")
			return std::make_shared<NavierStokesVarForm>(resources);
		if (formulation == "NavierStokesFSI")
			return std::make_shared<NavierStokesFSIVarForm>(resources);
		if (formulation == "OperatorSplitting")
			return std::make_shared<OperatorSplittingVarForm>(resources);
		if (formulation == "IncompressibleLinearElasticity")
			return std::make_shared<IncompressibleElasticVarForm>(resources);
		if (formulation == "Bilaplacian")
			return std::make_shared<BilaplacianVarForm>(resources);

		if (is_scalar_formulation(formulation))
			return is_optimization
					   ? std::static_pointer_cast<VarForm>(std::make_shared<DifferentiableScalarVarForm>(resources))
					   : std::make_shared<ScalarVarForm>(resources);

		const bool homogenization = args.contains("/constraints/macro_displacement_gradient"_json_pointer);

		if (homogenization)
		{
			if (args.contains("time") && !args["time"].is_null())
				return std::make_shared<NonlinearElasticTransientVarForm>(resources);
			return is_optimization
					   ? std::static_pointer_cast<VarForm>(std::make_shared<DifferentiableNonlinearElasticStaticVarForm>(resources))
					   : std::make_shared<NonlinearElasticStaticVarForm>(resources);
		}

		const bool has_contact = args.value("/contact/enabled"_json_pointer, false);
		const bool has_pressure = has_non_empty_entries(args, "/boundary_conditions/pressure_boundary"_json_pointer)
								  || has_non_empty_entries(args, "/boundary_conditions/pressure_cavity"_json_pointer);
		const bool has_file_constraints =
			has_non_empty_entries(args, "/constraints/hard"_json_pointer)
			|| has_non_empty_entries(args, "/constraints/soft"_json_pointer);
		const bool has_periodic_constraints =
			has_non_empty_entries(args, "/boundary_conditions/periodic"_json_pointer);
		const json zero_mean = args.contains("/constraints/zero_mean"_json_pointer)
								   ? args.at("/constraints/zero_mean"_json_pointer)
								   : json(false);
		const bool has_zero_mean_constraints =
			(zero_mean.is_boolean() && zero_mean.get<bool>())
			|| (zero_mean.is_array() && !zero_mean.empty());
		const bool has_constraints =
			has_file_constraints || has_periodic_constraints || has_zero_mean_constraints;

		if (is_linear_elastic_formulation(formulation)
			&& !has_contact && !has_pressure && !has_constraints
			&& !needs_nonlinear_transient_form(args))
		{
			return is_optimization
					   ? std::static_pointer_cast<VarForm>(std::make_shared<DifferentiableLinearElasticVarForm>(resources))
					   : std::make_shared<LinearElasticVarForm>(resources);
		}

		if (args.contains("time") && !args["time"].is_null())
		{
			return is_optimization
					   ? std::static_pointer_cast<VarForm>(std::make_shared<DifferentiableNonlinearElasticTransientVarForm>(resources))
					   : std::make_shared<NonlinearElasticTransientVarForm>(resources);
		}

		return is_optimization
				   ? std::static_pointer_cast<VarForm>(std::make_shared<DifferentiableNonlinearElasticStaticVarForm>(resources))
				   : std::make_shared<NonlinearElasticStaticVarForm>(resources);
	}
} // namespace polyfem::varform
