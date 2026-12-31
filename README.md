<h1 align="center">
<a href="https://polyfem.github.io/"><img alt="polyfem" src="https://polyfem.github.io/img/polyfem.png" width="60%"></a>
</h1><br>

[![Build](https://github.com/polyfem/polyfem/actions/workflows/continuous.yml/badge.svg?label=test)](https://github.com/polyfem/polyfem/actions/workflows/continuous.yml)
[![codecov](https://codecov.io/github/polyfem/polyfem/graph/badge.svg?token=ZU9KLLTTDT)](https://codecov.io/github/polyfem/polyfem)
[![Nightly](https://github.com/polyfem/polyfem/actions/workflows/nightly.yml/badge.svg)](https://github.com/polyfem/polyfem/actions/workflows/nightly.yml)
[![Docs](https://github.com/polyfem/polyfem/actions/workflows/docs.yml/badge.svg)](https://polyfem.github.io/polyfem)

PolyFEM is a polyvalent C++ FEM library.

Compilation
-----------

PolyFEM is tested on Windows, macOS, and Linux. A source build requires:

- CMake 3.25 or newer;
- a C++17 compiler;
- Git and an internet connection during the first CMake configuration, which downloads the C++ dependencies; and
- Python 3, including its development headers, unless Python expressions are disabled with `-DPOLYFEM_WITH_PYTHON=OFF`.

Ninja is optional, but recommended for consistent cross-platform build commands. Configure and build PolyFEM with:

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build

To build without Ninja, omit `-G Ninja`; CMake will select a generator available on the system.

The graphical application `polyfem_app` is built only with `-DPOLYFEM_WITH_APP=ON`. On Linux, it needs `zenity` for the file dialog; on macOS and Windows, the native dialogs are used.

On macOS, the current CMake setup does not work with SuiteSparse installed via MacPorts. Please either use Homebrew or disable SPQR with `-DPOLYSOLVE_WITH_SPQR=OFF`.


### Optional

The formula for higher-order bases can be regenerated at CMake time using external Python scripts. Regeneration additionally requires:

- `numpy` and `sympy`
- `quadpy`

Usage
-----

The main executable, `PolyFEM_bin`, is a command-line program. It needs one input: a JSON file (`--json`), a YAML file (`--yaml`), an HDF5 file (`--hdf5`), or a checkpoint (`--checkpoint`). For example, run:

    ./PolyFEM_bin --json simulation.json --output_dir results

and use `--help` for all the options. The graphical application `polyfem_app` (see above) opens JSON and HDF5 files.

A more detailed documentation can be found on the [website](https://polyfem.github.io/).

### HDF5 input: Python expression limitation

Python expression scripts stored in an HDF5 bundle must be self-contained with
respect to bundled files. PolyFEM extracts the requested script to a temporary
file; it does not extract sibling files or redirect Python's file reads and
imports through the HDF5 resource reader. For example, reading a data file
beside `__file__` will not find that file inside the bundle.

Files accessed indirectly by Python are not automatically discovered or embedded
in checkpoints. Installed Python packages must remain available in the runtime
environment. Ordinary filesystem inputs retain their normal Python file-access
behavior.

Documentation
-------------

The full documentation can be found at [https://polyfem.github.io/](https://polyfem.github.io/)

Community Projects
------------------

- [PolyFEM Blender Plugin](https://github.com/ETSim/PolyFEMBlenderPlugin) provides a community-maintained Blender interface for creating and running PolyFEM scenes.



License
-------

The code of PolyFEM itself is licensed under [MIT License](LICENSE). However, please be mindful of third-party libraries which are used by PolyFEM and may be available under a different license.

Citation
--------

If you use PolyFEM in your project, please consider citing our work:

```bibtex
@misc{polyfem,
  author = {Teseo Schneider and Jérémie Dumas and Xifeng Gao and Denis Zorin and Daniele Panozzo},
  title = {{Polyfem}},
  howpublished = "\url{https://polyfem.github.io/}",
  year = {2019},
}
```

```bibtex
@article{Schneider:2019:PFM,
  author = {Schneider, Teseo and Dumas, J{\'e}r{\'e}mie and Gao, Xifeng and Botsch, Mario and Panozzo, Daniele and Zorin, Denis},
  title = {Poly-Spline Finite-Element Method},
  journal = {ACM Trans. Graph.},
  volume = {38},
  number = {3},
  month = mar,
  year = {2019},
  url = {http://doi.acm.org/10.1145/3313797},
  publisher = {ACM}
}
```

```bibtex
@article{Schneider:2018:DSA,
    author = {Teseo Schneider and Yixin Hu and Jérémie Dumas and Xifeng Gao and Daniele Panozzo and Denis Zorin},
    journal = {ACM Transactions on Graphics},
    link = {},
    month = {10},
    number = {6},
    publisher = {Association for Computing Machinery (ACM)},
    title = {Decoupling Simulation Accuracy from Mesh Quality},
    volume = {37},
    year = {2018}
}
```

Acknowledgments & Funding
--------
The software is being developed in the [Geometric Computing Lab](https://cims.nyu.edu/gcl/index.html) at NYU Courant Institute of Mathematical Sciences and the University of Victoria, Canada.


This work was partially supported by:

* the NSF CAREER award 1652515
* the NSF grant IIS-1320635
* the NSF grant DMS-1436591
* the NSF grant 1835712
* the SNSF grant P2TIP2_175859
* the NSERC grant RGPIN-2021-03707
* the NSERC grant DGECR-2021-00461
* Adobe Research
* nTopology
