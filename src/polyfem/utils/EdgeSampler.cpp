#include "EdgeSampler.hpp"

#include <array>
#include <cassert>
#include <vector>

namespace polyfem
{
	namespace utils
	{
		namespace
		{
			/// Samples the segments between the given points, both ends included.
			void sample_segments(const int resolution, const std::vector<std::array<Eigen::RowVector3d, 2>> &segments, Eigen::MatrixXd &samples)
			{
				samples.resize(segments.size() * resolution, 3);
				const Eigen::VectorXd t = Eigen::VectorXd::LinSpaced(resolution, 0, 1);
				for (int e = 0; e < segments.size(); ++e)
					samples.middleRows(e * resolution, resolution) = (1 - t.array()).matrix() * segments[e][0] + t * segments[e][1];
			}
		} // namespace

		void EdgeSampler::sample_2d_cube(const int resolution, Eigen::MatrixXd &samples)
		{
			samples.resize(4 * resolution, 2);

			const Eigen::MatrixXd t = Eigen::VectorXd::LinSpaced(resolution, 0, 1);
			samples.setConstant(-1);

			int n = 0;
			samples.block(n, 0, resolution, 1) = Eigen::MatrixXd::Ones(resolution, 1);
			samples.block(n, 1, resolution, 1) = t;
			n += resolution;

			samples.block(n, 0, resolution, 1) = t;
			samples.block(n, 1, resolution, 1) = Eigen::MatrixXd::Ones(resolution, 1);
			n += resolution;

			samples.block(n, 0, resolution, 1) = Eigen::MatrixXd::Zero(resolution, 1);
			samples.block(n, 1, resolution, 1) = t;
			n += resolution;

			samples.block(n, 0, resolution, 1) = t;
			samples.block(n, 1, resolution, 1) = Eigen::MatrixXd::Zero(resolution, 1);
			n += resolution;

			assert(long(n) == samples.rows());
			assert(samples.minCoeff() >= 0);
			assert(samples.maxCoeff() <= 1);
		}

		void EdgeSampler::sample_2d_simplex(const int resolution, Eigen::MatrixXd &samples)
		{
			samples.resize(3 * resolution, 2);

			const Eigen::MatrixXd t = Eigen::VectorXd::LinSpaced(resolution, 0, 1);
			samples.setConstant(-1);

			int n = 0;
			samples.block(n, 0, resolution, 1) = t;
			samples.block(n, 1, resolution, 1) = Eigen::MatrixXd::Ones(resolution, 1) - t;
			n += resolution;

			samples.block(n, 0, resolution, 1) = Eigen::MatrixXd::Zero(resolution, 1);
			samples.block(n, 1, resolution, 1) = t;
			n += resolution;

			samples.block(n, 0, resolution, 1) = t;
			samples.block(n, 1, resolution, 1) = Eigen::MatrixXd::Zero(resolution, 1);
			n += resolution;

			assert(long(n) == samples.rows());
			assert(samples.minCoeff() >= 0);
			assert(samples.maxCoeff() <= 1);
		}

		void EdgeSampler::sample_3d_simplex(const int resolution, Eigen::MatrixXd &samples)
		{
			samples.resize(6 * resolution, 3);
			samples.setZero();
			const Eigen::MatrixXd t = Eigen::VectorXd::LinSpaced(resolution, 0, 1);
			const Eigen::MatrixXd oo = Eigen::VectorXd::Ones(resolution);
			// X
			int ii = 0;
			samples.block(ii * resolution, 0, resolution, 1) = t;
			samples.block(ii * resolution, 1, resolution, 1).setZero();
			samples.block(ii * resolution, 2, resolution, 1).setZero();

			// Y
			++ii;
			samples.block(ii * resolution, 0, resolution, 1).setZero();
			samples.block(ii * resolution, 1, resolution, 1) = t;
			samples.block(ii * resolution, 2, resolution, 1).setZero();

			// Z
			++ii;
			samples.block(ii * resolution, 0, resolution, 1).setZero();
			samples.block(ii * resolution, 1, resolution, 1).setZero();
			samples.block(ii * resolution, 2, resolution, 1) = t;

			++ii;
			samples.block(ii * resolution, 0, resolution, 1) = oo - t;
			samples.block(ii * resolution, 1, resolution, 1) = t;
			samples.block(ii * resolution, 2, resolution, 1).setZero();

			++ii;
			samples.block(ii * resolution, 0, resolution, 1).setZero();
			samples.block(ii * resolution, 1, resolution, 1) = oo - t;
			samples.block(ii * resolution, 2, resolution, 1) = t;

			++ii;
			samples.block(ii * resolution, 0, resolution, 1) = t;
			samples.block(ii * resolution, 1, resolution, 1).setZero();
			samples.block(ii * resolution, 2, resolution, 1) = oo - t;
		}

		void EdgeSampler::sample_3d_cube(const int resolution, Eigen::MatrixXd &samples)
		{
			samples.resize(12 * resolution, 3);
			const Eigen::MatrixXd t = Eigen::VectorXd::LinSpaced(resolution, 0, 1);
			// X
			int ii = 0;
			samples.block(ii * resolution, 0, resolution, 1) = t;
			samples.block(ii * resolution, 1, resolution, 1).setZero();
			samples.block(ii * resolution, 2, resolution, 1).setZero();

			++ii;
			samples.block(ii * resolution, 0, resolution, 1) = t;
			samples.block(ii * resolution, 1, resolution, 1).setOnes();
			samples.block(ii * resolution, 2, resolution, 1).setZero();

			++ii;
			samples.block(ii * resolution, 0, resolution, 1) = t;
			samples.block(ii * resolution, 1, resolution, 1).setZero();
			samples.block(ii * resolution, 2, resolution, 1).setOnes();

			++ii;
			samples.block(ii * resolution, 0, resolution, 1) = t;
			samples.block(ii * resolution, 1, resolution, 1).setOnes();
			samples.block(ii * resolution, 2, resolution, 1).setOnes();

			// Y
			++ii;
			samples.block(ii * resolution, 0, resolution, 1).setZero();
			samples.block(ii * resolution, 1, resolution, 1) = t;
			samples.block(ii * resolution, 2, resolution, 1).setZero();

			++ii;
			samples.block(ii * resolution, 0, resolution, 1).setOnes();
			samples.block(ii * resolution, 1, resolution, 1) = t;
			samples.block(ii * resolution, 2, resolution, 1).setZero();

			++ii;
			samples.block(ii * resolution, 0, resolution, 1).setZero();
			samples.block(ii * resolution, 1, resolution, 1) = t;
			samples.block(ii * resolution, 2, resolution, 1).setOnes();

			++ii;
			samples.block(ii * resolution, 0, resolution, 1).setOnes();
			samples.block(ii * resolution, 1, resolution, 1) = t;
			samples.block(ii * resolution, 2, resolution, 1).setOnes();

			// Z
			++ii;
			samples.block(ii * resolution, 0, resolution, 1).setZero();
			samples.block(ii * resolution, 1, resolution, 1).setZero();
			samples.block(ii * resolution, 2, resolution, 1) = t;

			++ii;
			samples.block(ii * resolution, 0, resolution, 1).setOnes();
			samples.block(ii * resolution, 1, resolution, 1).setZero();
			samples.block(ii * resolution, 2, resolution, 1) = t;

			++ii;
			samples.block(ii * resolution, 0, resolution, 1).setZero();
			samples.block(ii * resolution, 1, resolution, 1).setOnes();
			samples.block(ii * resolution, 2, resolution, 1) = t;

			++ii;
			samples.block(ii * resolution, 0, resolution, 1).setOnes();
			samples.block(ii * resolution, 1, resolution, 1).setOnes();
			samples.block(ii * resolution, 2, resolution, 1) = t;
		}

		void EdgeSampler::sample_3d_prism(const int resolution, Eigen::MatrixXd &samples)
		{
			const Eigen::RowVector3d a(0, 0, 0), b(1, 0, 0), c(0, 1, 0), z(0, 0, 1);
			sample_segments(resolution, {{{a, b}}, {{b, c}}, {{c, a}}, {{a + z, b + z}}, {{b + z, c + z}}, {{c + z, a + z}}, {{a, a + z}}, {{b, b + z}}, {{c, c + z}}}, samples);
		}

		void EdgeSampler::sample_3d_pyramid(const int resolution, Eigen::MatrixXd &samples)
		{
			const Eigen::RowVector3d a(0, 0, 0), b(1, 0, 0), c(1, 1, 0), d(0, 1, 0), apex(0, 0, 1 - 1e-8);
			sample_segments(resolution, {{{a, b}}, {{b, c}}, {{c, d}}, {{d, a}}, {{a, apex}}, {{b, apex}}, {{c, apex}}, {{d, apex}}}, samples);
		}
	} // namespace utils
} // namespace polyfem
