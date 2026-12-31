#include "JSONUtils.hpp"

#include <polyfem/io/ResourceIO.hpp>
#include <polyfem/utils/StringUtils.hpp>
#include <polyfem/utils/Logger.hpp>

#include <jse/jse.h>

#include <Eigen/Geometry>

namespace polyfem
{
	namespace utils
	{
		namespace
		{
			std::string logical_parent(const std::string &path)
			{
				const std::filesystem::path parent = std::filesystem::path(path).parent_path();
				return parent.empty() ? "." : parent.generic_string();
			}
		} // namespace

		std::unique_ptr<const io::ResourceIO> apply_common_params(json &args, const io::ResourceIO &resources)
		{
			if (!args.contains("common"))
				return nullptr;
			const std::string common_path = args["common"].get<std::string>();
			if (common_path.empty())
				return nullptr;

			json common_params = json::parse(resources.read_string(common_path));
			auto common_resources = resources.with_root(logical_parent(common_path));
			const bool has_explicit_root = common_params.contains("root_path")
										   && common_params["root_path"].is_string()
										   && !common_params["root_path"].get<std::string>().empty();
			if (has_explicit_root)
				common_resources = common_resources->with_root(common_params["root_path"].get<std::string>());
			common_params.erase("root_path");
			if (auto nested_resources = apply_common_params(common_params, *common_resources))
				common_resources = std::move(nested_resources);

			json patch;
			if (args.contains("patch"))
			{
				patch = args["patch"];
				args.erase("patch");
			}
			args.erase("root_path");
			common_params.merge_patch(args);
			if (!patch.empty())
				common_params = common_params.patch(patch);
			args = std::move(common_params);
			args.erase("common");
			// Preserve the caller's resource root unless this common file explicitly
			// overrides it. Historically, paths inherited from a common file were
			// resolved against the top-level input; merely locating the common file
			// must not silently reroot the merged simulation.
			return has_explicit_root ? std::move(common_resources) : nullptr;
		}

		void apply_common_params(json &args)
		{
			if (!args.contains("common"))
				return;

			const std::string common_params_path = resolve_path(args["common"], args["root_path"]);

			if (common_params_path.empty())
				return;

			const std::filesystem::path common_path(common_params_path);
			const io::FileSystemIO resources(common_path.parent_path());
			json common_params = json::parse(resources.read_string(common_path.filename().string()));

			// Recursively apply common params
			const bool has_root_path = common_params.contains("root_path");
			if (has_root_path)
				common_params["root_path"] = resolve_path(common_params["root_path"], common_params_path);
			else
				common_params["root_path"] = common_params_path;
			apply_common_params(common_params);

			// If there is a root path in the common params, it overrides the one in the current params.
			// This is somewhat backwards as normally current params override common params, but this is
			// an easy way to make sure that the relative paths in common are correct.
			if (has_root_path)
				args["root_path"] = common_params["root_path"];

			json patch;
			if (args.contains("patch"))
			{
				patch = args["patch"];
				args.erase("patch");
			}

			common_params.merge_patch(args);
			if (!patch.empty())
				common_params = common_params.patch(patch);
			args = common_params;

			args.erase("common"); // Remove common params from the final json
		}

		namespace
		{
			/// Checks the entries of a separate boundary condition file and adds them with their defaults.
			void append_sidecar_entries(const json &sidecar, const json &rules, const bool strict, const std::string &path, json &expanded)
			{
				jse::JSE jse;
				jse.strict = strict;
				for (json entry : sidecar)
				{
					if (!jse.verify_json(entry, rules))
						log_and_throw_error("Invalid entry in dirichlet_boundary file {}:\n{}", path, jse.log2str());
					expanded.push_back(jse.inject_defaults(entry, rules));
				}
			}
		} // namespace

		void expand_bc_sidecars(json &args, const json &rules, const bool strict)
		{
			if (!args.contains("boundary_conditions"))
				return;

			json &bcs = args["boundary_conditions"];
			if (!bcs.contains("dirichlet_boundary") || !bcs["dirichlet_boundary"].is_array())
				return;

			const json root_path = args.contains("root_path") ? args["root_path"] : json("");

			json expanded = json::array();
			for (const auto &entry : bcs["dirichlet_boundary"])
			{
				if (entry.is_string())
				{
					const std::string path = resolve_path(entry, root_path);
					if (std::filesystem::path(path).extension() == ".json")
					{
						std::ifstream file(path);
						if (!file.is_open())
							log_and_throw_error("Unable to open dirichlet_boundary {} file", path);

						json sidecar;
						try
						{
							file >> sidecar;
						}
						catch (const std::exception &e)
						{
							log_and_throw_error("Invalid JSON in dirichlet_boundary file {}: {}", path, e.what());
						}
						file.close();

						if (!sidecar.is_array())
							log_and_throw_error("dirichlet_boundary file {} must contain an array", path);

						append_sidecar_entries(sidecar, rules, strict, path, expanded);
						continue;
					}
				}
				expanded.push_back(entry);
			}
			bcs["dirichlet_boundary"] = expanded;
		}

		void expand_bc_sidecars(
			json &args,
			const json &rules,
			const io::ResourceIO &resources,
			const bool strict)
		{
			if (!args.contains("boundary_conditions"))
				return;

			json &bcs = args["boundary_conditions"];
			if (!bcs.contains("dirichlet_boundary") || !bcs["dirichlet_boundary"].is_array())
				return;

			json expanded = json::array();
			for (const auto &entry : bcs["dirichlet_boundary"])
			{
				if (entry.is_string())
				{
					const std::string path = entry.get<std::string>();
					if (std::filesystem::path(path).extension() == ".json")
					{
						json sidecar;
						try
						{
							sidecar = json::parse(resources.read_string(path));
						}
						catch (const std::exception &e)
						{
							log_and_throw_error(
								"Unable to read dirichlet_boundary resource {}: {}", path, e.what());
						}

						if (!sidecar.is_array())
							log_and_throw_error("dirichlet_boundary resource {} must contain an array", path);

						append_sidecar_entries(sidecar, rules, strict, path, expanded);
						continue;
					}
				}
				expanded.push_back(entry);
			}
			bcs["dirichlet_boundary"] = expanded;
		}

		Eigen::Matrix3d to_rotation_matrix(const json &jr, std::string mode)
		{
			std::transform(mode.begin(), mode.end(), mode.begin(), ::tolower);

			if (jr.is_array() && jr.empty())
			{
				return Eigen::Matrix3d::Identity(3, 3);
			}

			const auto check_size = [&](const Eigen::Index size, const Eigen::Index expected) {
				if (size != expected)
					log_and_throw_error("Rotation {} with rotation_mode \"{}\" needs {} entries.", jr.dump(), mode, expected);
			};

			Eigen::VectorXd r;
			if (jr.is_number() || jr.size() == 1)
			{
				if (mode != "x" && mode != "y" && mode != "z")
					log_and_throw_error("Rotation {} is a single angle, which needs rotation_mode \"x\", \"y\" or \"z\", not \"{}\".", jr.dump(), mode);
				r.setZero(3);
				r[mode[0] - 'x'] = (jr.is_number() ? jr : jr[0]).get<double>();
			}
			else
			{
				r = jr;
			}

			if (mode == "axis_angle")
			{
				check_size(r.size(), 4);
				double angle = deg2rad(r[0]); // NOTE: assumes input angle is in degrees
				Eigen::Vector3d axis = r.tail<3>().normalized();
				return Eigen::AngleAxisd(angle, axis).toRotationMatrix();
			}

			if (mode == "quaternion")
			{
				check_size(r.size(), 4);
				Eigen::Vector4d q = r.normalized(); // x, y, z, w
				return Eigen::Quaterniond(q).toRotationMatrix();
			}

			// The following expect the input is given in degrees
			r = deg2rad(r);

			if (mode == "rotation_vector")
			{
				check_size(r.size(), 3);
				double angle = r.norm();
				if (angle != 0)
				{
					return Eigen::AngleAxisd(angle, r / angle).toRotationMatrix();
				}
				else
				{
					return Eigen::Matrix3d::Identity();
				}
			}

			if (mode.empty() || mode.find_first_not_of("xyz") != std::string::npos)
				log_and_throw_error(
					"Unknown rotation_mode \"{}\"; use a sequence of the letters x, y, and z, or axis_angle, quaternion, or rotation_vector.", mode);
			// The angles are about x, y, and z; the last ones can be missing if the mode does not use them.
			const int n_used = *std::max_element(mode.begin(), mode.end()) - 'x' + 1;
			if (r.size() < n_used)
				check_size(r.size(), n_used);
			else if (r.size() > 3)
				check_size(r.size(), 3);

			Eigen::Matrix3d R = Eigen::Matrix3d::Identity();

			for (int i = 0; i < mode.size(); i++)
			{
				int j = mode[i] - 'x';
				Eigen::Vector3d axis = Eigen::Vector3d::Zero();
				axis[j] = 1;
				R = Eigen::AngleAxisd(r[j], axis).toRotationMatrix() * R;
			}

			return R;
		}

		bool is_param_valid(const json &params, const std::string &key)
		{
			return !params.is_null() && params.contains(key) && !params[key].is_null();
		}
	} // namespace utils
} // namespace polyfem
