#include "ExpressionValue.hpp"

#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/StringUtils.hpp>

#include <units/units.hpp>

#include <igl/PI.h>

#include <tinyexpr.h>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <memory>
#ifdef POLYFEM_WITH_PYTHON
// pybind11 enables a debug-only reference counter when NDEBUG is not defined.
// On MSVC that path can fail with C2480 because it uses a function-local
// thread_local variable. Keep the workaround scoped to pybind11's headers.
#if defined(_MSC_VER) && !defined(NDEBUG) && !defined(PYBIND11_HANDLE_REF_DEBUG)
#define POLYFEM_RESTORE_NDEBUG_AFTER_PYBIND11
#define NDEBUG
#endif
#include <pybind11/embed.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#ifdef POLYFEM_RESTORE_NDEBUG_AFTER_PYBIND11
#undef NDEBUG
#undef POLYFEM_RESTORE_NDEBUG_AFTER_PYBIND11
#endif
#endif

#include <iostream>

namespace polyfem
{
	using namespace io;

	namespace utils
	{
		bool python_gil_held()
		{
#ifdef POLYFEM_WITH_PYTHON
			return Py_IsInitialized() && PyGILState_Check();
#else
			return false;
#endif
		}

#ifdef POLYFEM_WITH_PYTHON
		namespace py = pybind11;

		namespace
		{
			class PythonInterpreter
			{
			public:
				static PythonInterpreter &instance()
				{
					static PythonInterpreter interpreter;
					return interpreter;
				}

				PythonInterpreter(const PythonInterpreter &) = delete;
				PythonInterpreter &operator=(const PythonInterpreter &) = delete;

			private:
				PythonInterpreter()
				{
					if (!Py_IsInitialized())
					{
						// Keep the embedded interpreter alive for the process lifetime.
						// Python-backed ExpressionValues may be destroyed during static
						// teardown, and finalizing first makes their py::object cleanup unsafe.
#ifdef POLYFEM_PYTHON_EXECUTABLE
						PyConfig config;
						PyConfig_InitPythonConfig(&config);

						wchar_t *program_raw = Py_DecodeLocale(POLYFEM_PYTHON_EXECUTABLE, nullptr);
						if (program_raw == nullptr)
						{
							PyConfig_Clear(&config);
							log_and_throw_error("Failed to decode Python executable path.");
						}

						PyStatus status = PyConfig_SetString(&config, &config.program_name, program_raw);
						PyMem_RawFree(program_raw);
						if (PyStatus_Exception(status))
						{
							PyConfig_Clear(&config);
							log_and_throw_error("Failed to configure embedded Python program_name.");
						}

						guard_ = new py::scoped_interpreter(&config);
#else
						guard_ = new py::scoped_interpreter();
#endif
						// Creating the interpreter leaves its lock with this thread. Release it: every
						// use below acquires it again, and other threads evaluate expressions as well.
						PyEval_SaveThread();
					}
				}

				~PythonInterpreter() = default;

				py::scoped_interpreter *guard_ = nullptr;
			};

			void ensure_python_interpreter()
			{
				try
				{
					(void)PythonInterpreter::instance();
				}
				catch (const std::exception &e)
				{
					log_and_throw_error(fmt::format("Failed to initialize embedded Python: {}", e.what()));
				}
			}

			std::shared_ptr<py::object> make_python_object_holder(py::object value)
			{
				return std::shared_ptr<py::object>(
					new py::object(std::move(value)),
					[](py::object *object) {
						if (Py_IsInitialized())
						{
							py::gil_scoped_acquire gil;
							delete object;
						}
						else
						{
							(void)object->release();
							delete object;
						}
					});
			}

			py::object load_python_value_function(const std::string &path, const std::string &function_name)
			{
				ensure_python_interpreter();
				py::gil_scoped_acquire gil;

				py::module_ importlib_util = py::module_::import("importlib.util");
				py::module_ pathlib = py::module_::import("pathlib");

				py::object resolved_path = pathlib.attr("Path")(path).attr("resolve")();
				std::string module_name = resolved_path.attr("stem").cast<std::string>();
				std::string resolved_path_str = py::str(resolved_path).cast<std::string>();

				py::object spec = importlib_util.attr("spec_from_file_location")(module_name, resolved_path_str);
				if (spec.is_none())
					log_and_throw_error(fmt::format("Unable to create Python module spec from '{}'", resolved_path_str));

				py::object loader = spec.attr("loader");
				if (loader.is_none())
					log_and_throw_error(fmt::format("Python module '{}' has no loader", resolved_path_str));

				py::object module = importlib_util.attr("module_from_spec")(spec);
				loader.attr("exec_module")(module);

				if (!py::hasattr(module, function_name.c_str()))
					log_and_throw_error(fmt::format("Python expression file '{}' must define a function named '{}'", resolved_path_str, function_name));

				py::object value = module.attr(function_name.c_str());
				if (!PyCallable_Check(value.ptr()))
					log_and_throw_error(fmt::format("Python attribute '{}' in '{}' is not callable", function_name, resolved_path_str));

				return value;
			}
		} // namespace

		void ExpressionValue::init_python(const std::string &path, const std::string &function_name)
		{
			clear();

			py::object value = load_python_value_function(path, function_name);
			auto callable = make_python_object_holder(std::move(value));

			sfunc_ = [callable](double x, double y, double z, double t, int index) -> double {
				py::gil_scoped_acquire gil;
				py::object out = (*callable)(x, y, z, t, index);

				try
				{
					return out.cast<double>();
				}
				catch (const py::cast_error &)
				{
					log_and_throw_error("Python expression must return a scalar convertible to double");
					return 0;
				}
			};
		}

#endif

		static double min(double a, double b) { return a < b ? a : b; }
		static double max(double a, double b) { return a > b ? a : b; }
		static double smoothstep(double a)
		{
			if (a < 0)
				return 0;
			else if (a > 1)
				return 1;
			else
				return (3 * pow(a, 2)) - (2 * pow(a, 3));
		}
		static double half_smoothstep(double a)
		{
			double b = (a + 1.) / 2.;
			return 2. * smoothstep(b) - 1.;
		}
		static double deg2rad(double d) { return d * igl::PI / 180.0; }
		static double rotate_2D_x(double x, double y, double theta)
		{
			return x * cos(theta) - y * sin(theta);
		}
		static double rotate_2D_y(double x, double y, double theta)
		{
			return x * sin(theta) + y * cos(theta);
		}
		static double smooth_abs(double x, double k)
		{
			return tanh(k * x) * x;
		}
		static double iflargerthanzerothenelse(double check, double ttrue, double ffalse)
		{
			return check >= 0 ? ttrue : ffalse;
		}
		static double sign(double x)
		{
			return (0 < x) - (x < 0);
		}
		static double compare(double a, double b)
		{
			return a < b ? 1.0 : 0.0;
		}

		/// Coordinates and time of the evaluation that runs on this thread. A compiled expression reads
		/// them from here, so all threads and all copies of an ExpressionValue can share it.
		static thread_local struct
		{
			double x, y, z, t;
		} arguments;
		static double argument_x() { return arguments.x; }
		static double argument_y() { return arguments.y; }
		static double argument_z() { return arguments.z; }
		static double argument_t() { return arguments.t; }

		/// tinyexpr applies a sign before the power, -x^2 is (-x)^2. Here the signs become factors, which are applied after it.
		static std::string signs_after_powers(const std::string &expr)
		{
			if (expr.find('^') == std::string::npos)
				return expr;

			std::string result;
			char previous = '('; // the last operator, or 0 after a number or a name
			for (size_t i = 0; i < expr.size();)
			{
				const char c = expr[i];
				size_t length = 1;
				if (std::isdigit((unsigned char)c) || c == '.')
				{
					char *end;
					std::strtod(expr.c_str() + i, &end); // its exponent can have a sign
					length = std::max<size_t>(1, end - (expr.c_str() + i));
					previous = 0;
				}
				else if (std::isalpha((unsigned char)c))
				{
					while (i + length < expr.size() && (std::isalnum((unsigned char)expr[i + length]) || expr[i + length] == '_'))
						++length;
					previous = 0;
				}
				else if ((c == '-' || c == '+') && previous != 0 && std::string("(,+-*/%").find(previous) != std::string::npos)
				{
					// A remainder does not depend on the sign of the divisor.
					if (c == '-' && previous != '%')
						result += previous == '/' ? "-1/" : "-1*";
					++i;
					continue;
				}
				else if (!std::isspace((unsigned char)c) && !(previous == '^' && (c == '-' || c == '+')))
					previous = c;

				result.append(expr, i, length);
				i += length;
			}
			return result;
		}

		ExpressionValue::ExpressionValue()
		{
			clear();
		}

		void ExpressionValue::clear()
		{
			expr_ = "";
			mat_ = nullptr;
			mat_expr_ = {};
			sfunc_ = nullptr;
			tfunc_ = nullptr;
			value_ = 0;
			t_index_.clear();
			t_tolerance_ = 0;
			index_ = -1;
			compiled_expr_ = nullptr;
			unit_ = units::precise_unit();
		}

		void ExpressionValue::init(const double val)
		{
			clear();

			value_ = val;
		}

		void ExpressionValue::init(const Eigen::MatrixXd &val)
		{
			clear();

			mat_ = std::make_shared<Eigen::MatrixXd>(val);
		}

		void ExpressionValue::init(const std::string &expr, const io::ResourceIO &resources)
		{
			clear();

			if (expr.empty())
			{
				return;
			}

			std::string file_error; // why an existing file of this name is not a matrix
			try
			{
				if (resources.exists(expr) && !resources.is_group(expr))
				{
					file_error = "unknown error";
					mat_ = resources.read_shared_matrix(expr);
					return;
				}
			}
			catch (const std::exception &e)
			{
				if (!file_error.empty())
					file_error = e.what();
			}

			expr_ = signs_after_powers(expr);

			const std::vector<te_variable> vars = {
				{"x", (const void *)argument_x, TE_FUNCTION0},
				{"y", (const void *)argument_y, TE_FUNCTION0},
				{"z", (const void *)argument_z, TE_FUNCTION0},
				{"t", (const void *)argument_t, TE_FUNCTION0},
				{"min", (const void *)min, TE_FUNCTION2},
				{"max", (const void *)max, TE_FUNCTION2},
				{"smoothstep", (const void *)smoothstep, TE_FUNCTION1},
				{"half_smoothstep", (const void *)half_smoothstep, TE_FUNCTION1},
				{"deg2rad", (const void *)deg2rad, TE_FUNCTION1},
				{"rotate_2D_x", (const void *)rotate_2D_x, TE_FUNCTION3},
				{"rotate_2D_y", (const void *)rotate_2D_y, TE_FUNCTION3},
				{"if", (const void *)iflargerthanzerothenelse, TE_FUNCTION3},
				{"compare", (const void *)compare, TE_FUNCTION2},
				{"smooth_abs", (const void *)smooth_abs, TE_FUNCTION2},
				{"sign", (const void *)sign, TE_FUNCTION1},
			};

			int err;
			compiled_expr_.reset(te_compile(expr_.c_str(), vars.data(), vars.size(), &err), te_free);
			if (!compiled_expr_ && !file_error.empty())
				log_and_throw_error("Unable to read a matrix from the file '{}': {}", expr, file_error);
			if (!compiled_expr_)
			{
				logger().error("Unable to parse: {}", expr);
				logger().error("Error near character {}.", err);
				log_and_throw_error("Invalid expression '{}'.", expr);
			}
		}

		void ExpressionValue::init(const json &vals, const io::ResourceIO &resources)
		{
			clear();

			if (vals.is_number())
			{
				init(vals.get<double>());
			}
			else if (vals.is_boolean())
			{
				init(vals.get<bool>() ? 1. : 0.);
			}
			else if (vals.is_array())
			{
				if (vals.empty() || vals[0].is_number())
				{
					auto mat = std::make_shared<Eigen::MatrixXd>(vals.size(), 1);

					for (int i = 0; i < mat->size(); ++i)
					{
						if (!vals[i].is_number())
							log_and_throw_error("Expression arrays must contain either only numbers or only expressions.");
						(*mat)(i) = vals[i].get<double>();
					}
					mat_ = mat;
				}
				else
				{
					mat_expr_ = std::vector<ExpressionValue>(vals.size());

					for (int i = 0; i < vals.size(); ++i)
					{
						mat_expr_[i].init(vals[i], resources);
						if (unit_type_set_)
						{
							mat_expr_[i].unit_type_ = unit_type_;
							mat_expr_[i].unit_type_set_ = true;
						}
					}
				}

				check_time_table();
			}
			else if (vals.is_object())
			{
				units::precise_unit unit;
				if (vals.contains("unit"))
				{
					if (!vals["unit"].is_string())
						log_and_throw_error("Expression object 'unit' must be a string.");

					const std::string unit_str = vals["unit"].get<std::string>();
					if (!unit_str.empty())
						unit = units::unit_from_string(unit_str);
				}

				if (vals.contains("file_name"))
				{
#ifndef POLYFEM_WITH_PYTHON
					log_and_throw_error(
						"Python expression '{}' requested, but PolyFEM was built without Python support. "
						"Reconfigure with -DPOLYFEM_WITH_PYTHON=ON to enable Python expressions.",
						vals["file_name"].dump());
#else
					if (!vals["file_name"].is_string())
						log_and_throw_error("Python expression 'file_name' must be a string.");
					if (!vals.contains("function_name") || !vals["function_name"].is_string())
						log_and_throw_error("Python expression '{}' must include a string 'function_name'.", vals["file_name"].get<std::string>());

					const std::string path = resources.materialize(vals["file_name"].get<std::string>()).string();
					const std::string function_name = vals["function_name"].get<std::string>();

					init_python(path, function_name);
					unit_ = unit;
					return;
#endif
				}

				if (!vals.contains("value"))
					log_and_throw_error("Expression object must contain either 'value' or 'file_name'.");

				init(vals["value"], resources);
				unit_ = unit;
			}
			else
			{
				init(vals.get<std::string>(), resources);
			}
		}

		void ExpressionValue::init(const std::function<double(double x, double y, double z)> &func)
		{
			clear();

			sfunc_ = [func](double x, double y, double z, double t, int index) { return func(x, y, z); };
		}

		void ExpressionValue::init(const std::function<double(double x, double y, double z, double t)> &func)
		{
			clear();
			sfunc_ = [func](double x, double y, double z, double t, int index) { return func(x, y, z, t); };
		}

		void ExpressionValue::init(const std::function<double(double x, double y, double z, double t, int index)> &func)
		{
			clear();
			sfunc_ = func;
		}

		void ExpressionValue::init(const std::function<Eigen::MatrixXd(double x, double y, double z)> &func, const int coo)
		{
			clear();

			tfunc_ = [func](double x, double y, double z, double t) { return func(x, y, z); };
			tfunc_coo_ = coo;
		}

		void ExpressionValue::init(const std::function<Eigen::MatrixXd(double x, double y, double z, double t)> &func, const int coo)
		{
			clear();

			tfunc_ = func;
			tfunc_coo_ = coo;
		}

		void ExpressionValue::set_t(const json &t)
		{
			if (t.is_array())
			{
				t_index_.clear();
				for (int i = 0; i < t.size(); ++i)
					t_index_[t[i].get<double>()] = i;

				double distance = 1; // smallest distance between two times
				for (auto it = t_index_.begin(); it != t_index_.end() && std::next(it) != t_index_.end(); ++it)
					distance = std::min(distance, std::next(it)->first - it->first);
				// The tables may be rounded to three digits, closer times need more digits.
				constexpr double ROUNDING = 1e-3;
				constexpr double EPS = 1e-9;
				t_tolerance_ = distance > (1 - EPS) * ROUNDING ? (1 + EPS) * 0.5 * ROUNDING : 0.25 * distance;

				check_time_table();
			}
		}

		void ExpressionValue::check_time_table() const
		{
			const size_t n_values = mat_size() + mat_expr_.size();
			if (n_values > 0 && !t_index_.empty() && t_index_.size() != n_values)
				log_and_throw_error("'time_reference' has {} different times for {} values.", t_index_.size(), n_values);
		}

		int ExpressionValue::list_index(const double t, const int index) const
		{
			const int n_values = mat_size() + mat_expr_.size();
			int i = index_ >= 0 ? index_ : index;
			if (!t_index_.empty())
			{
				auto nearest = t_index_.lower_bound(t);
				if (nearest == t_index_.end() || (nearest != t_index_.begin() && t - std::prev(nearest)->first < nearest->first - t))
					--nearest;
				// After the last time the last value stays, the solvers also prepare the step after the end.
				if (std::abs(nearest->first - t) > t_tolerance_ && t < t_index_.rbegin()->first)
					log_and_throw_error("The time {} is not in 'time_reference'.", t);
				i = nearest->second;
			}
			else if (i < 0)
				log_and_throw_error("A list or a file with {} values cannot be used here without 'time_reference', use a single value or an expression.", n_values);

			if (i >= n_values)
				log_and_throw_error("The value {} is requested from a list or a file with {} values.", i, n_values);
			return i;
		}

		double ExpressionValue::operator()(double x, double y, double z, double t, int index) const
		{
			double result;
			if (expr_.empty())
			{
				if (mat_size() > 0)
					result = (*mat_)(list_index(t, index));
				else if (!mat_expr_.empty())
					result = mat_expr_[list_index(t, index)](x, y, z, t, index);
				else if (sfunc_)
					result = sfunc_(x, y, z, t, index);
				else if (tfunc_)
					result = tfunc_(x, y, z, t)(tfunc_coo_);
				else
					result = value_;
			}
			else
			{
				arguments = {x, y, z, t};
				result = te_eval(compiled_expr_.get());
			}

			return to_unit_type(result);
		}

		double ExpressionValue::to_unit_type(const double value) const
		{
			if (unit_.base_units().empty())
				return value;
			if (!unit_.is_convertible(unit_type_))
				log_and_throw_error(fmt::format("Cannot convert {} to {}", units::to_string(unit_), units::to_string(unit_type_)));

			return units::convert(value, unit_, unit_type_);
		}

		Eigen::MatrixXd ExpressionValue::get_mat() const
		{
			assert(is_mat());
			return mat_->unaryExpr([this](const double value) { return to_unit_type(value); });
		}
	} // namespace utils
} // namespace polyfem
