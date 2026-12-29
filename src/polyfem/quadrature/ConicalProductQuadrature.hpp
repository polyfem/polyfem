#pragma once

#include "Quadrature.hpp"

namespace polyfem::quadrature
{
	/// @brief Stroud's conical product rule on the reference triangle or
	/// tetrahedron (vertices the origin and the unit vectors), of any order.
	///
	/// Gauss-Jacobi rules in collapsed coordinates, ceil((order + 1) / 2) points
	/// per direction: exact for polynomials of total degree <= order, with
	/// positive weights (summing to the simplex's volume) and interior points.
	/// It uses more points than the rules of TriQuadrature and TetQuadrature;
	/// use it for the orders they lack or where their weights are not all positive.
	/// @param[in] dim 2 or 3
	/// @param[in] order degree of exactness
	/// @param[out] quad points (one per row) and weights
	void conical_product_quadrature(const int dim, const int order, Quadrature &quad);
} // namespace polyfem::quadrature
