# Appendix. Installation and Environment Setup Guide

Sample projects for CLion 2026.1 (OpenMP and MPI, with their CMakeLists.txt) and the Python environment check program.

| Listing | Book section | File | Description |
|---|---|---|---|
| Listing A.2 | A.3.2. OpenMP project | [`CMakeLists.txt`](clion_openmp/CMakeLists.txt) | CMakeLists.txt for an OpenMP project in CLion (OpenMP_Examples is the name of the project and of the executable) |
| Listing A.3 | A.3.3. MPI project | [`CMakeLists.txt`](clion_mpi/CMakeLists.txt) | CMakeLists.txt for an MPI project in CLion (for C++, MPI::MPI_C is replaced by MPI::MPI_CXX) |
| Listing A.4 | A.4. Verifying the installation | [`check_environment.py`](check_environment.py) | Python environment check program: it checks the version, the number of cores, process creation and the optional presence of NumPy |

## How to compile and run

**check_environment.py**
```
python check_environment.py   (python3 on Linux)
```
