#include "GrowthElasticity.hpp"

#include <polyfem/assembler/HGODispersion.hpp>
#include <polyfem/assembler/IsochoricNeoHookean.hpp>
#include <polyfem/assembler/MatParams.hpp>
#include <polyfem/assembler/VolumePenalty.hpp>

#include <polyfem/utils/AutodiffTypes.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/StringUtils.hpp>

#include <Eigen/Eigenvalues>

#include <cmath>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <utility>

namespace polyfem::assembler
{
	namespace
	{
		// ------------------------------------------------------------------
		// Local-state helpers: identical to ThermoElasticity's (same
		// MixedNonLinearAssemblerData layout: phi = displacement,
		// psi = scalar field; here the scalar field is the growth theta).
		// ------------------------------------------------------------------
		template <typename T>
		void get_local_state(
			const MixedNonLinearAssemblerData &data,
			const int dim,
			Eigen::Matrix<T, Eigen::Dynamic, 1> &local_state)
		{
			const int n_phi_bases = int(data.phi_vals.basis_values.size());
			const int n_psi_bases = int(data.psi_vals.basis_values.size());
			const int phi_local_size = n_phi_bases * dim;
			const int local_size = phi_local_size + n_psi_bases;

			Eigen::VectorXd values = Eigen::VectorXd::Zero(local_size);
			for (int i = 0; i < n_phi_bases; ++i)
			{
				const auto &bs = data.phi_vals.basis_values[i];
				for (const auto &global : bs.global)
				{
					for (int d = 0; d < dim; ++d)
						values(i * dim + d) += global.val * data.x_phi(global.index * dim + d);
				}
			}

			for (int i = 0; i < n_psi_bases; ++i)
			{
				const auto &bs = data.psi_vals.basis_values[i];
				for (const auto &global : bs.global)
					values(phi_local_size + i) += global.val * data.x_psi(global.index);
			}

			DiffScalarBase::setVariableCount(local_size);
			local_state.resize(local_size);

			const AutoDiffAllocator<T> allocate_auto_diff_scalar;
			for (int i = 0; i < local_size; ++i)
				local_state(i) = allocate_auto_diff_scalar(i, values(i));
		}

		template <typename T>
		void displacement_gradient_at_quad(
			const MixedNonLinearAssemblerData &data,
			const Eigen::Matrix<T, Eigen::Dynamic, 1> &local_state,
			const int p,
			const int dim,
			Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3> &grad_u)
		{
			grad_u.resize(dim, dim);
			for (int k = 0; k < grad_u.size(); ++k)
				grad_u(k) = T(0);

			for (int i = 0; i < data.phi_vals.basis_values.size(); ++i)
			{
				const auto &bs = data.phi_vals.basis_values[i];
				const Eigen::Matrix<double, Eigen::Dynamic, 1, 0, 3, 1> grad = bs.grad.row(p);
				assert(grad.size() == dim);

				for (int d = 0; d < dim; ++d)
				{
					for (int c = 0; c < dim; ++c)
						grad_u(d, c) += grad(c) * local_state(i * dim + d);
				}
			}

			Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3> jac_it(dim, dim);
			for (int k = 0; k < jac_it.size(); ++k)
				jac_it(k) = T(data.phi_vals.jac_it[p](k));
			grad_u = grad_u * jac_it;
		}

		template <typename T>
		T growth_at_quad(
			const MixedNonLinearAssemblerData &data,
			const Eigen::Matrix<T, Eigen::Dynamic, 1> &local_state,
			const int p,
			const int dim)
		{
			const int phi_local_size = int(data.phi_vals.basis_values.size()) * dim;
			T theta = T(0);
			for (int i = 0; i < data.psi_vals.basis_values.size(); ++i)
				theta += data.psi_vals.basis_values[i].val(p) * local_state(phi_local_size + i);
			return theta;
		}

		inline double value_of(const double x) { return x; }
		template <typename T>
		double value_of(const T &x) { return x.getValue(); }

		// ------------------------------------------------------------------
		// Per-element vector/scalar cell data.
		//
		// Minimal reader for legacy ASCII VTK cell data: CELL_DATA section,
		// arrays as "VECTORS <name> ...", "SCALARS <name> ..." or inside
		// "FIELD FieldData" as "<name> <ncomp> <ntuples> <dtype>". (The fiber
		// reader in MatParams.cpp handles VECTORS only.)
		// ------------------------------------------------------------------
		Eigen::MatrixXd read_vtk_cell_array(
			std::istream &in, const std::string &path, const std::string &field, const int ncomp_expected)
		{
			if (!in)
				log_and_throw_error("GrowthElasticity: cannot open '{}'", path);

			std::string line;
			bool in_cell_data = false;
			long n_cells = -1;

			while (std::getline(in, line))
			{
				std::istringstream ls(line);
				std::string tok;
				ls >> tok;

				if (tok == "CELL_DATA")
				{
					in_cell_data = true;
					ls >> n_cells;
					continue;
				}
				if (tok == "POINT_DATA")
				{
					in_cell_data = false;
					continue;
				}
				if (!in_cell_data)
					continue;

				long ntuples = n_cells;
				int ncomp = -1;
				std::string name;

				if (tok == "VECTORS")
				{
					ls >> name;
					ncomp = 3;
				}
				else if (tok == "FIELD")
				{
					continue; // array headers follow on their own lines
				}
				else if (tok == "SCALARS")
				{
					ls >> name;
					ncomp = 1;
					std::getline(in, line); // LOOKUP_TABLE line
				}
				else
				{
					// possible FIELD array header: <name> <ncomp> <ntuples> <dtype>
					name = tok;
					if (!(ls >> ncomp >> ntuples))
						continue;
				}

				if (name != field)
				{
					// skip this array's payload
					long remaining = ntuples * std::max(ncomp, 1);
					double dummy;
					while (remaining > 0 && in >> dummy)
						--remaining;
					continue;
				}

				if (ncomp != ncomp_expected)
					log_and_throw_error(
						"GrowthElasticity: field '{}' in '{}' has {} components, expected {}",
						field, path, ncomp, ncomp_expected);

				Eigen::MatrixXd values(ntuples, ncomp);
				for (long i = 0; i < ntuples; ++i)
					for (int c = 0; c < ncomp; ++c)
						if (!(in >> values(i, c)))
							log_and_throw_error(
								"GrowthElasticity: truncated field '{}' in '{}'", field, path);
				return values;
			}

			log_and_throw_error(
				"GrowthElasticity: cell field '{}' not found in '{}'", field, path);
			return Eigen::MatrixXd(); // unreachable
		}
	} // namespace

	namespace detail
	{
		class GrowthElasticityModel
		{
		public:
			void set_size(const int size)
			{
				size_ = size;
				for (auto &m : iso_)
					m->set_size(size);
				for (auto &m : fiber_)
					m->set_size(size);
				for (auto &m : vol_)
					m->set_size(size);
			}

			void add_multimaterial(const int index, const json &params, const Units &units, const io::ResourceIO &resources)
			{
				// ---- elastic material: the fitted MaterialSum composition
				if (!params.contains("elastic_material") || !params["elastic_material"].is_object())
					log_and_throw_error("GrowthElasticity requires elastic_material to be an elastic material object.");

				const json &em = params["elastic_material"];
				if (em.value("type", "") != "MaterialSum")
					log_and_throw_error(
						"GrowthElasticity requires elastic_material of type 'MaterialSum', got '{}'.",
						em.value("type", ""));

				if (index == 0)
				{
					iso_.clear();
					fiber_.clear();
					vol_.clear();
					normals_.clear();
					normal_growths_.clear();
					normal_files_.clear();
					growth_files_.clear();
				}

				if (!em.contains("models") || !em["models"].is_array() || em["models"].empty())
					log_and_throw_error("GrowthElasticity needs a list with at least one material in the \"models\" of elastic_material.");
				std::set<std::string> types;
				for (const json &child_in : em["models"])
				{
					json child = child_in;
					// forward parent identifiers, exactly as ThermoElasticity does
					if (params.contains("id"))
						child["id"] = params["id"];
					if (params.contains(MATERIAL_ELEMENT_INDEX))
						child[MATERIAL_ELEMENT_INDEX] = params[MATERIAL_ELEMENT_INDEX];

					const std::string type = child.value("type", "");
					if (!types.insert(type).second)
						log_and_throw_error("GrowthElasticity elastic_material has more than one {}, every type can be used once.", type);
					if (type == "IsochoricNeoHookean")
						add_child(iso_, index, child, units, resources);
					else if (type == "HGODispersion")
						add_child(fiber_, index, child, units, resources);
					else if (type == "VolumePenalty")
						add_child(vol_, index, child, units, resources);
					else
						log_and_throw_error(
							"GrowthElasticity elastic_material supports IsochoricNeoHookean, "
							"HGODispersion, VolumePenalty; got '{}'.",
							type);
				}
				// The models are shared by all bodies.
				if (index == 0)
					types_ = types;
				else if (types != types_)
					log_and_throw_error("All bodies with GrowthElasticity must have the same types of models in elastic_material, but {} differs from the previous ones.", em["models"].dump());

				// ---- reference wall normal n0 (required): per-element data or constant
				if (!params.contains("normal_direction"))
					log_and_throw_error("GrowthElasticity requires normal_direction.");
				const json &nd = params["normal_direction"];
				Normal &normal = resize_to(normals_, index);
				if (nd.is_array())
				{
					normal.per_element.reset();
					normal.constant = Eigen::Vector3d(
										  nd[0].get<double>(), nd[1].get<double>(), nd[2].get<double>())
										  .normalized();
				}
				else if (nd.is_object() && nd.value("type", "") == "per_element_file")
				{
					normal.per_element = read_cached(
						normal_files_, resources, nd.at("path").get<std::string>(), nd.value("field", "N0"), 3);
				}
				else
				{
					log_and_throw_error(
						"GrowthElasticity normal_direction must be a constant [x,y,z] "
						"or {type: per_element_file, path, field}.");
				}

				// ---- prescribed normal growth vn (optional; default 1 = pure
				// in-plane row; the candidate amended map supplies it per element)
				NormalGrowth &growth = resize_to(normal_growths_, index);
				growth = NormalGrowth();
				if (params.contains("normal_growth"))
				{
					const json &ng = params["normal_growth"];
					if (ng.is_number())
						growth.constant = ng.get<double>();
					else if (ng.is_object() && ng.value("type", "") == "per_element_file")
						growth.per_element = read_cached(
							growth_files_, resources, ng.at("path").get<std::string>(), ng.value("field", "VN"), 1);
					else
						log_and_throw_error(
							"GrowthElasticity normal_growth must be a number "
							"or {type: per_element_file, path, field}.");
				}
			}

			std::map<std::string, Assembler::ParamFunc> parameters() const
			{
				std::map<std::string, Assembler::ParamFunc> res;
				res["normal_growth"] = [this](const RowVectorNd &, const RowVectorNd &, double, int e) {
					return vn(e);
				};
				return res;
			}

			template <typename T>
			T compute_energy_aux(const MixedNonLinearAssemblerData &data) const
			{
				if (size_ != 3)
					log_and_throw_error("GrowthElasticity supports 3D only (in-plane growth needs a wall normal).");
				assert(data.phi_vals.basis_values.size() > 0);
				assert(data.psi_vals.basis_values.size() > 0);
				assert(data.phi_vals.quadrature.weights.size() == data.psi_vals.quadrature.weights.size());

				const int dim = size_;
				const int el_id = data.phi_vals.element_id;

				Eigen::Matrix<T, Eigen::Dynamic, 1> local_state;
				get_local_state(data, dim, local_state);

				const Eigen::Vector3d n0v = n0(el_id);
				const double vn_e = vn(el_id);
				if (!(vn_e > 0))
					log_and_throw_error("GrowthElasticity: normal_growth must be positive, got {} on element {}.", vn_e, el_id);

				Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3> grad_u(dim, dim);
				Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3> F(dim, dim), Fgi(dim, dim), Fe(dim, dim);

				T energy = T(0);
				for (int p = 0; p < data.da.size(); ++p)
				{
					displacement_gradient_at_quad(data, local_state, p, dim, grad_u);

					F = grad_u;
					for (int d = 0; d < dim; ++d)
						F(d, d) += T(1);

					const T theta = growth_at_quad(data, local_state, p, dim);
					if (!(value_of(theta) > 0))
						log_and_throw_error(
							"GrowthElasticity: growth theta must stay positive; got {} on element {} "
							"(the growth-block feasibility filter is responsible for keeping iterates admissible).",
							value_of(theta), el_id);

					// Fg^-1 = I + (theta^{-1/2} - 1)(I - n0 x n0) + (vn^{-1} - 1) n0 x n0.
					// Identity-anchored form: at theta == 1, vn == 1 both coefficients
					// are exactly zero, so Fgi is the BITWISE identity for any normal
					// and the correction vanishes exactly.
					using std::sqrt;
					const T c_ip = T(1) / sqrt(theta) - T(1);
					const double c_n = 1.0 / vn_e - 1.0;
					for (int a = 0; a < dim; ++a)
						for (int b = 0; b < dim; ++b)
						{
							const double id = (a == b) ? 1.0 : 0.0;
							const double nn = n0v(a) * n0v(b);
							Fgi(a, b) = T(id) + c_ip * T(id - nn) + T(c_n * nn);
						}

					Fe = F * Fgi;
					const T Jg = theta * T(vn_e);

					// energy per intermediate volume: J^g * psi_e(Fe),
					// minus psi_e(F) so this form is the additive correction and
					// vanishes identically at theta = 1, vn = 1.
					const RowVectorNd pos = data.phi_vals.val.row(p);
					energy += (Jg * sum_energy<T>(pos, data.t, el_id, Fe)
							   - sum_energy<T>(pos, data.t, el_id, F))
							  * data.da(p);
				}

				return energy;
			}

			double driving_force(const int el_id, const RowVectorNd &pos, const double t, const Eigen::Matrix3d &Ce) const
			{
				if (size_ != 3)
					log_and_throw_error("GrowthElasticity supports 3D only.");
				const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(0.5 * (Ce + Ce.transpose()));
				if (es.info() != Eigen::Success || !(es.eigenvalues().minCoeff() > 0))
					log_and_throw_error("GrowthElasticity::driving_force: Ce is not positive definite on element {}.", el_id);
				// f_I depends on Ce only (objectivity), so any Fe with Fe^T Fe = Ce
				// will do; the symmetric root is the canonical choice.
				const Eigen::Matrix3d Fe = es.eigenvectors() * es.eigenvalues().cwiseSqrt().asDiagonal() * es.eigenvectors().transpose();
				const Eigen::Vector3d n0v = n0(el_id);

				using AD = DScalar1<double, Eigen::VectorXd>;
				DiffScalarBase::setVariableCount(1);
				const AD theta(0, 1.0);
				using std::sqrt;
				const AD c_ip = AD(1) / sqrt(theta) - AD(1);
				Eigen::Matrix<AD, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3> Fs(3, 3);
				for (int a = 0; a < 3; ++a)
					for (int b = 0; b < 3; ++b)
					{
						// Fe * Fgi(theta), Fgi = I + c_ip (I - n0 n0), vn = 1
						AD v = AD(Fe(a, b));
						for (int k = 0; k < 3; ++k)
						{
							const double ip = (k == b ? 1.0 : 0.0) - n0v(k) * n0v(b);
							v += AD(Fe(a, k) * ip) * c_ip;
						}
						Fs(a, b) = v;
					}
				const AD g = theta * sum_energy<AD>(pos, t, el_id, Fs);
				return -g.getGradient()(0);
			}

			Eigen::Vector3d wall_normal(const int el_id) const { return n0(el_id); }

			void grown_stresses(
				const int el_id, const RowVectorNd &pos, const double t,
				const Eigen::Matrix3d &F, const double theta,
				Eigen::Matrix3d &cauchy, Eigen::Matrix3d &pk1, Eigen::Matrix3d &pk2,
				double &energy) const
			{
				if (size_ != 3)
					log_and_throw_error("GrowthElasticity supports 3D only.");
				if (!(theta > 0))
					log_and_throw_error("GrowthElasticity::grown_stresses: growth theta must be positive; got {} on element {}.", theta, el_id);
				const double J = F.determinant();
				if (!(J > 0))
					log_and_throw_error("GrowthElasticity::grown_stresses: det F = {} on element {}.", J, el_id);

				// Fg^-1 in the identity-anchored form of the energy, so theta == 1,
				// vn == 1 gives Fe == F exactly.
				const Eigen::Vector3d n0v = n0(el_id);
				const double vn_e = vn(el_id);
				const Eigen::Matrix3d nn = n0v * n0v.transpose();
				const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
				const Eigen::Matrix3d Fgi = I + (1.0 / std::sqrt(theta) - 1.0) * (I - nn) + (1.0 / vn_e - 1.0) * nn;
				const Eigen::Matrix3d Fe = F * Fgi;
				const double Jg = theta * vn_e;

				// Pe = d psi_e / d Fe through the same templated child energies
				using AD = DScalar1<double, Eigen::VectorXd>;
				DiffScalarBase::setVariableCount(9);
				Eigen::Matrix<AD, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3> Fe_ad(3, 3);
				for (int a = 0; a < 3; ++a)
					for (int b = 0; b < 3; ++b)
						Fe_ad(a, b) = AD(a * 3 + b, Fe(a, b));
				const AD psi = sum_energy<AD>(pos, t, el_id, Fe_ad);
				Eigen::Matrix3d Pe;
				for (int a = 0; a < 3; ++a)
					for (int b = 0; b < 3; ++b)
						Pe(a, b) = psi.getGradient()(a * 3 + b);

				pk1 = Jg * Pe * Fgi.transpose();
				cauchy = pk1 * F.transpose() / J;
				pk2 = F.inverse() * pk1;
				energy = Jg * psi.getValue();
			}

		private:
			template <typename Child>
			void add_child(
				std::vector<std::unique_ptr<Child>> &list,
				const int index, const json &child, const Units &units, const io::ResourceIO &resources)
			{
				if (list.empty())
				{
					list.emplace_back(std::make_unique<Child>());
					if (size_ > 0) // robust to set_size/add_multimaterial call order
						list.front()->set_size(size_);
				}
				// multimaterial entries accumulate on the same child instances,
				// mirroring how SumModel forwards add_multimaterial per index
				list.front()->add_multimaterial(index, child, units, resources);
			}

			template <typename T>
			T sum_energy(const RowVectorNd &p, const double t, const int el_id,
						 const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3> &F) const
			{
				T e = T(0);
				for (const auto &m : iso_)
					e += m->elastic_energy(p, t, el_id, F);
				for (const auto &m : fiber_)
					e += m->elastic_energy(p, t, el_id, F);
				for (const auto &m : vol_)
					e += m->elastic_energy(p, t, el_id, F);
				return e;
			}

			Eigen::Vector3d n0(const int el_id) const
			{
				const Normal &normal = normals_.size() == 1 ? normals_[0] : normals_.at(el_id);
				if (normal.per_element)
				{
					const Eigen::MatrixXd &values = *normal.per_element;
					if (el_id < 0 || el_id >= values.rows())
						log_and_throw_error(
							"GrowthElasticity: element {} out of range of normal_direction data ({} rows).",
							el_id, values.rows());
					return values.row(el_id).transpose();
				}
				return normal.constant;
			}

			double vn(const int el_id) const
			{
				const NormalGrowth &growth = normal_growths_.size() == 1 ? normal_growths_[0] : normal_growths_.at(el_id);
				if (growth.per_element)
				{
					const Eigen::MatrixXd &values = *growth.per_element;
					if (el_id < 0 || el_id >= values.rows())
						log_and_throw_error(
							"GrowthElasticity: element {} out of range of normal_growth data ({} rows).",
							el_id, values.rows());
					return values(el_id, 0);
				}
				return growth.constant;
			}

			int size_ = -1;

			// concrete children (the fitted MaterialSum re-composed with the
			// SAME templated elastic_energy bodies the plain elastic path runs)
			std::vector<std::unique_ptr<IsochoricNeoHookean>> iso_;
			std::vector<std::unique_ptr<HGODispersion>> fiber_;
			std::vector<std::unique_ptr<VolumePenalty>> vol_;
			std::set<std::string> types_; ///< types of the models above

			using CellArray = std::shared_ptr<const Eigen::MatrixXd>;
			using CellArrayFiles = std::map<std::pair<std::string, std::string>, CellArray>;

			struct Normal
			{
				CellArray per_element; // rows are bound by the global element id, or:
				Eigen::Vector3d constant{0.0, 0.0, 1.0};
			};
			struct NormalGrowth
			{
				CellArray per_element; // rows are bound by the global element id, or:
				double constant = 1.0; // default: pure in-plane row
			};

			template <typename Entry>
			static Entry &resize_to(std::vector<Entry> &entries, const int index)
			{
				if (index >= int(entries.size()))
					entries.resize(index + 1);
				return entries[index];
			}

			// Every element of a body names the same file: read it once.
			static CellArray read_cached(
				CellArrayFiles &files, const io::ResourceIO &resources, const std::string &path, const std::string &field, const int ncomp)
			{
				CellArray &file = files[{resources.canonical_path(path), field}];
				if (!file)
				{
					auto values = std::make_shared<Eigen::MatrixXd>(read_growth_cell_array(resources, path, field, ncomp));
					if (ncomp == 3)
						values->rowwise().normalize();
					file = std::move(values);
				}
				return file;
			}

			// One entry per element, or a single one for a uniform material.
			std::vector<Normal> normals_;
			std::vector<NormalGrowth> normal_growths_;
			CellArrayFiles normal_files_, growth_files_;
		};
	} // namespace detail

	Eigen::MatrixXd read_growth_cell_array(
		const io::ResourceIO &resources, const std::string &path, const std::string &field, const int ncomp_expected)
	{
		auto in = resources.open(path, false);
		return read_vtk_cell_array(*in, resources.describe(path), field, ncomp_expected);
	}

	GrowthElasticity::GrowthElasticity()
		: model_(std::make_unique<detail::GrowthElasticityModel>())
	{
	}

	GrowthElasticity::~GrowthElasticity() = default;

	std::map<std::string, Assembler::ParamFunc> GrowthElasticity::parameters() const
	{
		return model().parameters();
	}

	void GrowthElasticity::set_size(const int size)
	{
		Assembler::set_size(size);
		model().set_size(size);
	}

	void GrowthElasticity::add_multimaterial(const int index, const json &params, const Units &units, const io::ResourceIO &resources)
	{
		model().add_multimaterial(index, params, units, resources);
	}

	double GrowthElasticity::compute_energy(const MixedNonLinearAssemblerData &data) const
	{
		return model().compute_energy_aux<double>(data);
	}

	Eigen::VectorXd GrowthElasticity::compute_gradient(const MixedNonLinearAssemblerData &data) const
	{
		const auto energy = model().compute_energy_aux<DScalar1<double, Eigen::VectorXd>>(data);
		return energy.getGradient();
	}

	void GrowthElasticity::compute_hessian(const MixedNonLinearAssemblerData &data, LocalHessian &hessian) const
	{
		const auto energy = model().compute_energy_aux<DScalar2<double, Eigen::VectorXd, Eigen::MatrixXd>>(data);
		hessian.assign(energy.getHessian());
	}

	double GrowthElasticity::driving_force(const int el_id, const RowVectorNd &pos, const double t, const Eigen::Matrix3d &Ce) const
	{
		return model().driving_force(el_id, pos, t, Ce);
	}

	Eigen::Vector3d GrowthElasticity::wall_normal(const int el_id) const
	{
		return model().wall_normal(el_id);
	}

	void GrowthElasticity::grown_stresses(
		const int el_id, const RowVectorNd &pos, const double t,
		const Eigen::Matrix3d &F, const double theta,
		Eigen::Matrix3d &cauchy, Eigen::Matrix3d &pk1, Eigen::Matrix3d &pk2,
		double &energy) const
	{
		model().grown_stresses(el_id, pos, t, F, theta, cauchy, pk1, pk2, energy);
	}

	detail::GrowthElasticityModel &GrowthElasticity::model()
	{
		if (!model_)
			log_and_throw_error("GrowthElasticity used before initialization.");
		return *model_;
	}

	const detail::GrowthElasticityModel &GrowthElasticity::model() const
	{
		if (!model_)
			log_and_throw_error("GrowthElasticity used before initialization.");
		return *model_;
	}
} // namespace polyfem::assembler
