#pragma once

#include <polyfem/mesh/mesh3D/Mesh3D.hpp>
#include <polyfem/basis/ElementBases.hpp>
#include <polyfem/mesh/LocalBoundary.hpp>
#include <polyfem/basis/InterfaceData.hpp>

#include <Eigen/Dense>
#include <vector>
#include <map>

namespace polyfem
{
	namespace basis
	{
		class SplineBasis3d
		{
		public:
			static int build_bases(
				const mesh::Mesh3D &mesh,
				const std::string &assembler,
				const int quadrature_order,
				const int mass_quadrature_order,
				std::vector<ElementBases> &bases,
				std::vector<mesh::LocalBoundary> &local_boundary,
				std::map<int, InterfaceData> &poly_face_to_data);
		};
	} // namespace basis
} // namespace polyfem
