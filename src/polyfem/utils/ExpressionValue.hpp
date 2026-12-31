#pragma once

#include <polyfem/Common.hpp>
#include <polyfem/io/ResourceIO.hpp>
#include <map>
#include <memory>

#include <units/units.hpp>

struct te_expr;

namespace polyfem
{
	namespace utils
	{
		/// Whether the caller holds Python's interpreter lock. False without Python.
		/// Work that may invoke Python must stay on this thread until it releases the lock.
		bool python_gil_held();

		class ExpressionValue
		{
		public:
			ExpressionValue();

			void set_unit_type(const std::string &unit_type)
			{
				unit_type_ = units::unit_from_string(unit_type);
				unit_type_set_ = true;
				for (auto &expr : mat_expr_)
					expr.set_unit_type(unit_type);
			}

			void init(const json &vals, const io::ResourceIO &resources);
			void init(const double val);
			void init(const Eigen::MatrixXd &val);
			void init(const std::string &expr, const io::ResourceIO &resources);
#ifdef POLYFEM_WITH_PYTHON
			void init_python(const std::string &path, const std::string &function_name);
#endif

			void init(const std::function<double(double x, double y, double z)> &func);
			void init(const std::function<double(double x, double y, double z, double t)> &func);
			void init(const std::function<double(double x, double y, double z, double t, int index)> &func);

			void init(const std::function<Eigen::MatrixXd(double x, double y, double z)> &func, const int coo);
			void init(const std::function<Eigen::MatrixXd(double x, double y, double z, double t)> &func, const int coo);

			void set_t(const json &t);
			void set_index(const int index) { index_ = index; }

			double operator()(double x, double y, double z = 0, double t = 0, int index = -1) const;

			void clear();

			/// Independent of coordinates, time and index. Character checks on
			/// formulas are conservative (e.g. "exp" contains 'x').
			bool is_constant() const
			{
				return expr_.find_first_of("xyzt") == std::string::npos && mat_size() == 0 && mat_expr_.empty()
					   && t_index_.empty() && !sfunc_ && !tfunc_;
			}

			/// Potentially time-dependent: callbacks/time tables or a formula
			/// containing 't' (including conservative matches in function names).
			bool is_time_dependent() const
			{
				if (!t_index_.empty() || sfunc_ || tfunc_ || expr_.find('t') != std::string::npos)
					return true;
				for (const auto &value : mat_expr_)
					if (value.is_time_dependent())
						return true;
				return false;
			}

			bool is_zero() const
			{
				return expr_.empty() && mat_size() == 0 && mat_expr_.empty() && !sfunc_ && !tfunc_ && fabs(value_) < 1e-10;
			}
			bool is_mat() const
			{
				if (expr_.empty() && mat_size() > 0)
					return true;
				return false;
			}

			/// A list of numbers or expressions, one for each index or time.
			bool is_list() const { return is_mat() || !mat_expr_.empty(); }

			/// A list of values without times, which needs the index of an element.
			bool needs_index() const
			{
				return is_list() && t_index_.empty();
			}

			/// The list of values, converted to the unit type.
			Eigen::MatrixXd get_mat() const;

			/// Replace the list of values. As in init, numbers without a unit have the unit type.
			void set_mat(const Eigen::MatrixXd &mat)
			{
				assert(is_mat());
				assert(mat_->rows() == mat.rows());
				assert(mat_->cols() == mat.cols());
				mat_ = std::make_shared<Eigen::MatrixXd>(mat);
				unit_ = units::precise_unit();
			}

			double get_val() const
			{
				return value_;
			}

		private:
			/// Position in the list of values, from the time table or the element index.
			int list_index(const double t, const int index) const;
			void check_time_table() const;
			double to_unit_type(const double value) const;
			Eigen::Index mat_size() const { return mat_ ? mat_->size() : 0; }

			std::function<double(double x, double y, double z, double t, int index)> sfunc_;
			std::function<Eigen::MatrixXd(double x, double y, double z, double t)> tfunc_;
			int tfunc_coo_;

			std::string expr_;
			std::shared_ptr<const te_expr> compiled_expr_; ///< expr_ after parsing, set and cleared together with it
			double value_;
			std::shared_ptr<const Eigen::MatrixXd> mat_; ///< values by index or time, shared if read from the same file
			std::vector<ExpressionValue> mat_expr_;
			std::map<double, int> t_index_; ///< position in the list of values for every time
			double t_tolerance_ = 0;
			int index_ = -1;

			units::precise_unit unit_type_;
			units::precise_unit unit_;
			bool unit_type_set_ = false;
		};
	} // namespace utils
} // namespace polyfem
