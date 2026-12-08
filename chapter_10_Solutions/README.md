# Chapter 10. Annotated Solutions

Complete solutions to the challenges R1–R15 set in Chapter 9 and discussed in Chapter 10.

| Listing | Book section | File | Description |
|---|---|---|---|
| Listing 10.1 | MPI challenges | [`r1_prefix_mpi.c`](challenges_MPI/r1_prefix_mpi.c) | Challenge R1: distributed prefix sum with a local prefix and MPI_Exscan |
| Listing 10.2 | MPI challenges | [`r2_oddeven_mpi.c`](challenges_MPI/r2_oddeven_mpi.c) | Challenge R2: distributed odd-even transposition sort with merging and splitting of blocks |
| Listing 10.3 | MPI challenges | [`r3_cannon_mpi.c`](challenges_MPI/r3_cannon_mpi.c) | Challenge R3: matrix multiplication with Cannon's algorithm on a q × q grid of processes |
| Listing 10.4 | MPI challenges | [`r4_histogram_mpi.c`](challenges_MPI/r4_histogram_mpi.c) | Challenge R4: distributed histogram with broadcast of parameters and reduction of vectors |
| Listing 10.5 | OpenMP challenges | [`r5_prefix_omp.c`](challenges_OpenMP/r5_prefix_omp.c) | Challenge R5: two-pass parallel prefix sum with OpenMP |
| Listing 10.6 | OpenMP challenges | [`r6_life_omp.c`](challenges_OpenMP/r6_life_omp.c) | Challenge R6: Conway's Game of Life parallelised by rows with OpenMP |
| Listing 10.7 | OpenMP challenges | [`r7_sieve_omp.c`](challenges_OpenMP/r7_sieve_omp.c) | Challenge R7: segmented, parallel sieve of Eratosthenes with OpenMP |
| Listing 10.8 | OpenMP challenges | [`r8_max_omp.c`](challenges_OpenMP/r8_max_omp.c) | Challenge R8: maximum of a vector and its position with private variables and a critical section |
| Listing 10.9 | Python challenges | [`r9_search_threads.py`](challenges_Python/r9_search_threads.py) | Challenge R9: searching for a word in 200 files with a thread pool |
| Listing 10.10 | Python challenges | [`r10_life_pool.py`](challenges_Python/r10_life_pool.py) | Challenge R10: Game of Life by strips with a process pool and halo rows |
| Listing 10.11 | Python challenges | [`r11_primes_dynamic.py`](challenges_Python/r11_primes_dynamic.py) | Challenge R11: prime counting with imap_unordered and a progress bar |
| Listing 10.12 | Python challenges | [`r12_matrices_numpy.py`](challenges_Python/r12_matrices_numpy.py) | Challenge R12: matrix multiplication in pure Python with Pool and with NumPy |
| Listing 10.13 | CUDA challenges | [`r13_histogram_cuda.cu`](challenges_CUDA/r13_histogram_cuda.cu) | Challenge R13: 256-bin histogram with atomics in global memory and with local histograms in shared memory |
| Listing 10.14 | CUDA challenges | [`r14_life_cuda.cu`](challenges_CUDA/r14_life_cuda.cu) | Challenge R14: Game of Life with one thread per cell, two grids and pointer swapping |
| Listing 10.15 | CUDA challenges | [`r15_pi_cuda.cu`](challenges_CUDA/r15_pi_cuda.cu) | Challenge R15: Monte Carlo estimation of π with one generator per thread and per-block reduction |

## How to compile and run

**r1_prefix_mpi.c**
```
Linux / macOS: mpicc -O2 r1_prefix_mpi.c -o r1_prefix_mpi && mpiexec -n 4 ./r1_prefix_mpi
Windows (MinGW + MS-MPI): gcc r1_prefix_mpi.c -o r1_prefix_mpi.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 4 r1_prefix_mpi.exe
```

**r2_oddeven_mpi.c**
```
Linux / macOS: mpicc -O2 r2_oddeven_mpi.c -o r2_oddeven_mpi && mpiexec -n 4 ./r2_oddeven_mpi
Windows (MinGW + MS-MPI): gcc r2_oddeven_mpi.c -o r2_oddeven_mpi.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 4 r2_oddeven_mpi.exe
```

**r3_cannon_mpi.c**
```
Linux / macOS: mpicc -O2 r3_cannon_mpi.c -o r3_cannon_mpi -lm && mpiexec -n 4 ./r3_cannon_mpi
Windows (MinGW + MS-MPI): gcc r3_cannon_mpi.c -o r3_cannon_mpi.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 4 r3_cannon_mpi.exe
```

**r4_histogram_mpi.c**
```
Linux / macOS: mpicc -O2 r4_histogram_mpi.c -o r4_histogram_mpi && mpiexec -n 4 ./r4_histogram_mpi
Windows (MinGW + MS-MPI): gcc r4_histogram_mpi.c -o r4_histogram_mpi.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 4 r4_histogram_mpi.exe
```

**r5_prefix_omp.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp r5_prefix_omp.c -o r5_prefix_omp && ./r5_prefix_omp
Visual Studio (console): cl /O2 /openmp:llvm r5_prefix_omp.c && r5_prefix_omp.exe
```

**r6_life_omp.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp r6_life_omp.c -o r6_life_omp && ./r6_life_omp
Visual Studio (console): cl /O2 /openmp:llvm r6_life_omp.c && r6_life_omp.exe
```

**r7_sieve_omp.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp r7_sieve_omp.c -o r7_sieve_omp -lm && ./r7_sieve_omp
Visual Studio (console): cl /O2 /openmp:llvm r7_sieve_omp.c && r7_sieve_omp.exe
```

**r8_max_omp.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp r8_max_omp.c -o r8_max_omp -lm && ./r8_max_omp
Visual Studio (console): cl /O2 /openmp:llvm r8_max_omp.c && r8_max_omp.exe
```

**r9_search_threads.py**
```
python r9_search_threads.py   (python3 on Linux)
```

**r10_life_pool.py**
```
python r10_life_pool.py   (python3 on Linux)
```

**r11_primes_dynamic.py**
```
python r11_primes_dynamic.py   (python3 on Linux)
```

**r12_matrices_numpy.py**
```
python r12_matrices_numpy.py   (python3 on Linux)
```

**r13_histogram_cuda.cu**
```
Google Colab (T4 GPU): a %%writefile r13_histogram_cuda.cu cell, then !nvcc -arch=sm_75 r13_histogram_cuda.cu -o r13_histogram_cuda && ./r13_histogram_cuda
```

**r14_life_cuda.cu**
```
Google Colab (T4 GPU): a %%writefile r14_life_cuda.cu cell, then !nvcc -arch=sm_75 r14_life_cuda.cu -o r14_life_cuda && ./r14_life_cuda
```

**r15_pi_cuda.cu**
```
Google Colab (T4 GPU): a %%writefile r15_pi_cuda.cu cell, then !nvcc -arch=sm_75 r15_pi_cuda.cu -o r15_pi_cuda && ./r15_pi_cuda
```

> The Windows commands are for the Command Prompt (cmd). For Visual Studio, see Section 4.2.2 of the book; for CLion, Section A.3.3 of the Appendix. With Open MPI, if more processes than cores are requested, add `--oversubscribe`.
