# Generated files

The scripts in this folder write C++ code. They need `sympy` (1.13 or newer) and `numpy`; format their output with `clang-format`.
Run them in this folder. `cmake -DPOLYFEM_REGENERATE_AUTOGEN=ON` runs `eigs.py`, `p_bases.py`, `q_bases.py`, and
`elasticity_rhs.py` during the build if they are newer than the files that they write.

| Command | Output | Content |
| --- | --- | --- |
| `python p_bases.py ./` | `auto_p_bases.*` | Triangle and tetrahedron Lagrange bases |
| `python p_bases.py ./ --bernstein` | `auto_b_bases.*` | Triangle and tetrahedron Bernstein bases |
| `python q_bases.py ./` | `auto_q_bases*` | Quad and hexahedron bases |
| `python pyramid_bases.py ./` | `auto_pyramid_bases.*` | Pyramid bases |
| `python eigs.py ./` | `auto_eigs.*` | Eigenvalues of symmetric 2x2 and 3x3 matrices |
| `python elasticity_rhs.py ./` | `auto_elasticity_rhs.*` | Right-hand sides of manufactured elasticity solutions |
| `python diff_elastic_energy.py ./elastic_energies` | `elastic_energies/*.hpp` | Gradients and Hessians of the AMIPS and volume penalty energies |
| `python generate_mooney_rivlin.py` | printed, saved in `auto_mooney_rivlin_gradient_hessian.cpp` | Gradient and Hessian of the Mooney-Rivlin energy |
| `python generate_rotation_mtx.py` | printed | Points rotated and translated by six parameters, and their derivatives |

`quadrature/` has the scripts that write the quadrature rules `auto_triangle*.ipp`, `auto_tetrahedron*.ipp`, and `auto_pyramid.ipp`.
