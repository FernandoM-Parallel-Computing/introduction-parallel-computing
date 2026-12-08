# Chapter 8. Parallel Computing Labs

The twenty labs of Chapter 8, organised in four blocks. The CUDA labs (block D) are also in the Colab notebook: [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FernandoM-Parallel-Computing/introduction-parallel-computing/blob/main/colab/CUDA_Labs_Colab.ipynb)

| Listing | Book section | File | Description |
|---|---|---|---|
| Listing 8.1 | 8.2.1. Lab 1: Point-to-point communication and measuring latency and bandwidth | [`p1_pingpong.c`](block_A_MPI/p1_pingpong.c) | Lab 1: measuring latency and bandwidth with a ping-pong between two processes |
| Listing 8.2 | 8.2.2. Lab 2: Matrix operations in distributed memory | [`p2_matrices.c`](block_A_MPI/p2_matrices.c) | Lab 2: matrix sum, trace and Frobenius norm with an irregular distribution of rows |
| Listing 8.3 | 8.2.3. Lab 3: Parallel dense matrix multiplication and performance analysis | [`p3_matmul_bench.c`](block_A_MPI/p3_matmul_bench.c) | Lab 3: matrix multiplication with separate measurement of computation and communication |
| Listing 8.4 | 8.2.4. Lab 4: Master-worker scheme with dynamic distribution | [`p4_master_worker.c`](block_A_MPI/p4_master_worker.c) | Lab 4: counting primes with a master-worker scheme and dynamic assignment of intervals |
| Listing 8.5 | 8.2.5. Lab 5: Heat equation with boundary exchange | [`p5_heat.c`](block_A_MPI/p5_heat.c) | Lab 5: one-dimensional heat equation with the Jacobi method, boundary exchange and global convergence |
| Listing 8.6 | 8.3.1. Lab 6: Parallel regions, variable scope and race conditions | [`p6_statistics.c`](block_B_OpenMP/p6_statistics.c) | Lab 6: mean, maximum and histogram of a vector with reduction, critical and atomic |
| Listing 8.7 | 8.3.2. Lab 7: Numerical integration and the speedup curve | [`p7_pi_scaling.c`](block_B_OpenMP/p7_pi_scaling.c) | Lab 7: speedup and efficiency table for the computation of π with an increasing number of threads |
| Listing 8.8 | 8.3.3. Lab 8: Matrix multiplication, cache locality and scaling | [`p8_matmul_order.c`](block_B_OpenMP/p8_matmul_order.c) | Lab 8: comparison of the i-j-k and i-k-j loop orders with different numbers of threads |
| Listing 8.9 | 8.3.4. Lab 9: Scheduling irregular loops with the Mandelbrot set | [`p9_mandelbrot.c`](block_B_OpenMP/p9_mandelbrot.c) | Lab 9: the Mandelbrot set with four different schedules and writing the image in PGM format |
| Listing 8.10 | 8.3.5. Lab 10: Recursive parallelism with tasks: quicksort | [`p10_quicksort.c`](block_B_OpenMP/p10_quicksort.c) | Lab 10: parallel quicksort with OpenMP tasks and verification of the result |
| Listing 8.11 | 8.4.1. Lab 11: Threads versus processes and the GIL | [`p11_threads_processes.py`](block_C_Python/p11_threads_processes.py) | Lab 11: CPU-bound and I/O-bound tasks run sequentially, with threads and with processes |
| Listing 8.12 | 8.4.2. Lab 12: The map-reduce pattern for counting words | [`p12_word_count.py`](block_C_Python/p12_word_count.py) | Lab 12: word count with the map-reduce pattern and a process pool |
| Listing 8.13 | 8.4.3. Lab 13: Monte Carlo in several dimensions | [`p13_hypersphere.py`](block_C_Python/p13_hypersphere.py) | Lab 13: volume of the 5-dimensional hypersphere by Monte Carlo with a process pool |
| Listing 8.14 | 8.4.4. Lab 14: A three-stage producer-consumer pipeline | [`p14_pipeline.py`](block_C_Python/p14_pipeline.py) | Lab 14: a three-stage pipeline (generate, filter and accumulate) with processes and bounded queues |
| Listing 8.15 | 8.4.5. Lab 15: Static and dynamic distribution with Mandelbrot in Python | [`p15_mandelbrot.py`](block_C_Python/p15_mandelbrot.py) | Lab 15: the Mandelbrot set in Python with static and dynamic distribution of rows |
| Listing 8.16 | 8.5.1. Lab 16: First kernel and the cost of copies | [`p16_copies.cu`](block_D_CUDA/p16_copies.cu) | Lab 16: vector addition with separate measurement of the copies and the kernel for increasing sizes |
| Listing 8.17 | 8.5.2. Lab 17: SAXPY, effective bandwidth and block size | [`p17_saxpy_blocks.cu`](block_D_CUDA/p17_saxpy_blocks.cu) | Lab 17: SAXPY with different block sizes and calculation of the effective and theoretical bandwidth |
| Listing 8.18 | 8.5.3. Lab 18: Parallel reduction, from atomics to shared memory | [`p18_reduction.cu`](block_D_CUDA/p18_reduction.cu) | Lab 18: summing a vector with atomic operations, with a reduction in shared memory and with prior accumulation in registers |
| Listing 8.19 | 8.5.4. Lab 19: Matrix product with tiling | [`p19_matmul_tiling.cu`](block_D_CUDA/p19_matmul_tiling.cu) | Lab 19: naive and tiled matrix product for several sizes, with performance in GFLOP/s |
| Listing 8.20 | 8.5.5. Lab 20: The Mandelbrot set on the GPU | [`p20_mandelbrot.cu`](block_D_CUDA/p20_mandelbrot.cu) | Lab 20: the Mandelbrot set on the GPU in single and double precision, with comparison against the CPU |

## How to compile and run

**p1_pingpong.c**
```
Linux / macOS: mpicc -O2 p1_pingpong.c -o p1_pingpong && mpiexec -n 2 ./p1_pingpong
Windows (MinGW + MS-MPI): gcc p1_pingpong.c -o p1_pingpong.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 2 p1_pingpong.exe
```

**p2_matrices.c**
```
Linux / macOS: mpicc -O2 p2_matrices.c -o p2_matrices -lm && mpiexec -n 3 ./p2_matrices
Windows (MinGW + MS-MPI): gcc p2_matrices.c -o p2_matrices.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 3 p2_matrices.exe
```

**p3_matmul_bench.c**
```
Linux / macOS: mpicc -O2 p3_matmul_bench.c -o p3_matmul_bench && mpiexec -n 4 ./p3_matmul_bench
Windows (MinGW + MS-MPI): gcc p3_matmul_bench.c -o p3_matmul_bench.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 4 p3_matmul_bench.exe
```

**p4_master_worker.c**
```
Linux / macOS: mpicc -O2 p4_master_worker.c -o p4_master_worker && mpiexec -n 4 ./p4_master_worker
Windows (MinGW + MS-MPI): gcc p4_master_worker.c -o p4_master_worker.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 4 p4_master_worker.exe
```

**p5_heat.c**
```
Linux / macOS: mpicc -O2 p5_heat.c -o p5_heat -lm && mpiexec -n 4 ./p5_heat
Windows (MinGW + MS-MPI): gcc p5_heat.c -o p5_heat.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 4 p5_heat.exe
```

**p6_statistics.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp p6_statistics.c -o p6_statistics && ./p6_statistics
Visual Studio (console): cl /O2 /openmp:llvm p6_statistics.c && p6_statistics.exe
```

**p7_pi_scaling.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp p7_pi_scaling.c -o p7_pi_scaling && ./p7_pi_scaling
Visual Studio (console): cl /O2 /openmp:llvm p7_pi_scaling.c && p7_pi_scaling.exe
```

**p8_matmul_order.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp p8_matmul_order.c -o p8_matmul_order && ./p8_matmul_order
Visual Studio (console): cl /O2 /openmp:llvm p8_matmul_order.c && p8_matmul_order.exe
```

**p9_mandelbrot.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp p9_mandelbrot.c -o p9_mandelbrot && ./p9_mandelbrot
Visual Studio (console): cl /O2 /openmp:llvm p9_mandelbrot.c && p9_mandelbrot.exe
```

**p10_quicksort.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp p10_quicksort.c -o p10_quicksort && ./p10_quicksort
Visual Studio (console): cl /O2 /openmp:llvm p10_quicksort.c && p10_quicksort.exe
```

**p11_threads_processes.py**
```
python p11_threads_processes.py   (python3 on Linux)
```

**p12_word_count.py**
```
python p12_word_count.py   (python3 on Linux)
```

**p13_hypersphere.py**
```
python p13_hypersphere.py   (python3 on Linux)
```

**p14_pipeline.py**
```
python p14_pipeline.py   (python3 on Linux)
```

**p15_mandelbrot.py**
```
python p15_mandelbrot.py   (python3 on Linux)
```

**p16_copies.cu**
```
Google Colab (T4 GPU): a %%writefile p16_copies.cu cell, then !nvcc -arch=sm_75 p16_copies.cu -o p16_copies && ./p16_copies
```

**p17_saxpy_blocks.cu**
```
Google Colab (T4 GPU): a %%writefile p17_saxpy_blocks.cu cell, then !nvcc -arch=sm_75 p17_saxpy_blocks.cu -o p17_saxpy_blocks && ./p17_saxpy_blocks
```

**p18_reduction.cu**
```
Google Colab (T4 GPU): a %%writefile p18_reduction.cu cell, then !nvcc -arch=sm_75 p18_reduction.cu -o p18_reduction && ./p18_reduction
```

**p19_matmul_tiling.cu**
```
Google Colab (T4 GPU): a %%writefile p19_matmul_tiling.cu cell, then !nvcc -arch=sm_75 p19_matmul_tiling.cu -o p19_matmul_tiling && ./p19_matmul_tiling
```

**p20_mandelbrot.cu**
```
Google Colab (T4 GPU): a %%writefile p20_mandelbrot.cu cell, then !nvcc -arch=sm_75 p20_mandelbrot.cu -o p20_mandelbrot && ./p20_mandelbrot
```

> The Windows commands are for the Command Prompt (cmd). For Visual Studio, see Section 4.2.2 of the book; for CLion, Section A.3.3 of the Appendix. With Open MPI, if more processes than cores are requested, add `--oversubscribe`.
