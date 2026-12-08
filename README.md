# Introduction to Parallel Computing — Source code

Code for all the examples, labs and challenges of the book **Introduction to Parallel Computing: Fundamentals, Architectures and Hands-On Programming with MPI, OpenMP, Python and CUDA**, by Dr. Fernando J. Moutinho (2026).

There is no need to copy the code from the book by hand: every program is here with the same file name and with a header that states the **chapter, section and listing number** where it appears in the book. To find a program, look up the listing number you see in the book (for example, *Listing 7.6*) in the tables below.

## How to download the code

- **The whole repository:** green **Code > Download ZIP** button, or `git clone https://github.com/FernandoM-Parallel-Computing/introduction-parallel-computing.git`.
- **A single program:** open the file and click the download button (*Download raw file*).
- **The CUDA programs on Google Colab:** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FernandoM-Parallel-Computing/introduction-parallel-computing/blob/main/colab/CUDA_Labs_Colab.ipynb) (then: *Runtime > Change runtime type > T4 GPU*).

## Organisation

| Folder | Contents | Where it runs |
|---|---|---|
| [`chapter_04_MPI`](chapter_04_MPI) | Chapter 4. Message-Passing Programming: MPI | Your own computer (MS-MPI, Open MPI or MPICH) |
| [`chapter_05_OpenMP`](chapter_05_OpenMP) | Chapter 5. Shared-Memory Programming: OpenMP | Your own computer (gcc, Visual Studio or CLion) |
| [`chapter_06_Python`](chapter_06_Python) | Chapter 6. Parallel and Concurrent Computing in Python | Your own computer (Python 3) |
| [`chapter_07_CUDA`](chapter_07_CUDA) | Chapter 7. GPU Programming with CUDA | Google Colab (free T4 GPU) |
| [`chapter_08_Labs`](chapter_08_Labs) | Chapter 8. The 20 labs, in four blocks (MPI, OpenMP, Python and CUDA) | Your own computer; CUDA on Colab |
| [`chapter_10_Solutions`](chapter_10_Solutions) | Chapter 10. Solutions to challenges R1–R15 | Your own computer; CUDA on Colab |
| [`appendix_Environments`](appendix_Environments) | Appendix. CLion projects and environment check | Your own computer |
| [`colab`](colab) | Notebook with all the CUDA programs ready to run | Google Colab |

Each folder has its own README with the exact commands to compile and run each program on Windows, Linux and Google Colab. Installing all the free software required is explained in the Appendix of the book.

## Index of listings

### Chapter 4. Message-Passing Programming: MPI

| Listing | Book section | File | Description |
|---|---|---|---|
| Listing 4.1 | 4.2. Structure of an MPI program in C and the six essential routines | [`hello_mpi.c`](chapter_04_MPI/hello_mpi.c) | "Hello world" program in MPI: each process reports its rank, the total number of processes and the host it is running on |
| Listing 4.6 | 4.2.3. Point-to-point send and receive | [`point_to_point.c`](chapter_04_MPI/point_to_point.c) | Point-to-point communication: process 0 sends a vector of eight numbers to process 1 |
| Listing 4.7 | 4.3.3. The MPI_Status structure | [`any_source.c`](chapter_04_MPI/any_source.c) | Receiving with wildcards: process 0 collects the results in the order in which the workers finish and identifies the sender through MPI_Status |
| Listing 4.8 | 4.4.2. Non-blocking operations | [`nonblocking.c`](chapter_04_MPI/nonblocking.c) | Non-blocking exchange of boundary values with the neighbours in a ring, overlapped with the computation of the interior of the vector |
| Listing 4.9 | 4.5.2. Prevention techniques | [`deadlock.c`](chapter_04_MPI/deadlock.c) | Exchanging large messages between two processes: the commented-out version can deadlock; the version with asymmetric ordering is always safe |
| Listing 4.10 | 4.5.2. Prevention techniques | [`sendrecv_ring.c`](chapter_04_MPI/sendrecv_ring.c) | Circular shift without risk of deadlock using MPI_Sendrecv |
| Listing 4.11 | 4.7.1. Token passing in a ring | [`token_ring.c`](chapter_04_MPI/token_ring.c) | Passing a token around a ring of processes and measuring the average latency per message |
| Listing 4.12 | 4.7.2. Computing π by numerical integration | [`pi_mpi.c`](chapter_04_MPI/pi_mpi.c) | Parallel computation of π with MPI_Bcast and MPI_Reduce |
| Listing 4.13 | 4.7.3. Summing a vector with irregular block distribution | [`sum_scatterv.c`](chapter_04_MPI/sum_scatterv.c) | Distributing a vector of arbitrary length with MPI_Scatterv and computing the global sum with MPI_Reduce |
| Listing 4.14 | 4.7.4. Matrix–vector product | [`matvec_mpi.c`](chapter_04_MPI/matvec_mpi.c) | Product of an 8 × 8 matrix by a vector with row distribution, broadcast of the vector and gathering with MPI_Allgather |
| Listing 4.15 | 4.7.5. Dense matrix multiplication | [`matmul_mpi.c`](chapter_04_MPI/matmul_mpi.c) | Dense matrix multiplication with row distribution, broadcast of B and time measurement with MPI_Wtime |

### Chapter 5. Shared-Memory Programming: OpenMP

| Listing | Book section | File | Description |
|---|---|---|---|
| Listing 5.1 | 5.1.3. Directives, clauses and compilation | [`hello_omp.c`](chapter_05_OpenMP/hello_omp.c) | First parallel region: each thread in the team prints its identifier and the size of the team |
| Listing 5.3 | 5.2.1. Shared and private variables | [`scope.c`](chapter_05_OpenMP/scope.c) | Behaviour of shared, private and firstprivate variables in a four-thread parallel region |
| Listing 5.4 | 5.2.2. Race conditions | [`race.c`](chapter_05_OpenMP/race.c) | A race condition in a shared histogram and two ways of fixing it: atomic for scattered updates and reduction for accumulating a scalar |
| Listing 5.5 | 5.3.1. The for construct | [`saxpy_omp.c`](chapter_05_OpenMP/saxpy_omp.c) | Parallel SAXPY operation and time measurement with different numbers of threads |
| Listing 5.6 | 5.3.2. The sections construct | [`sections.c`](chapter_05_OpenMP/sections.c) | Three independent computations on the same vector executed as parallel sections |
| Listing 5.7 | 5.4.1. The schedule clause | [`scheduling.c`](chapter_05_OpenMP/scheduling.c) | Comparison of the static, cyclic static, dynamic and guided schedules on a loop with iterations of increasing cost |
| Listing 5.8 | 5.4.2. Synchronisation directives | [`synchronization.c`](chapter_05_OpenMP/synchronization.c) | Comparing the cost of critical, atomic and reduction for updating a shared counter |
| Listing 5.9 | 5.5. Runtime routines and environment variables | [`environment.c`](chapter_05_OpenMP/environment.c) | Querying the runtime environment and the effect of the different ways of setting the number of threads |
| Listing 5.10 | 5.6. Task parallelism: task and taskwait | [`tasks.c`](chapter_05_OpenMP/tasks.c) | Recursive divide-and-conquer sum parallelised with OpenMP tasks |
| Listing 5.11 | 5.7.1. Computing π with the Monte Carlo method | [`pi_montecarlo.c`](chapter_05_OpenMP/pi_montecarlo.c) | Estimating π with Monte Carlo, with a private random number generator in each thread and a reduction of the counter |
| Listing 5.12 | 5.7.2. Matrix multiplication | [`matmul_omp.c`](chapter_05_OpenMP/matmul_omp.c) | Matrix multiplication with parallel for over the outer loop and measurement of performance in GFLOPS for 1, 2, 4… threads |

### Chapter 6. Parallel and Concurrent Computing in Python

| Listing | Book section | File | Description |
|---|---|---|---|
| Listing 6.1 | 6.1.2. The Global Interpreter Lock (GIL) | [`gil_threads.py`](chapter_06_Python/gil_threads.py) | Comparison between threads and processes in a CPU-bound task |
| Listing 6.2 | 6.2.1. Creating processes with Process | [`processes_basic.py`](chapter_06_Python/processes_basic.py) | Creating three child processes with multiprocessing.Process and waiting for them to finish |
| Listing 6.3 | 6.2.3. Data parallelism with Pool | [`pool_map.py`](chapter_06_Python/pool_map.py) | Counting the prime numbers up to two million with Pool.map and measuring the speedup |
| Listing 6.4 | 6.3.1. Queues: the producer-consumer pattern | [`producer_consumer.py`](chapter_06_Python/producer_consumer.py) | A producer and three consumers communicating through queues, with sentinels to signal the end of the work |
| Listing 6.5 | 6.3.2. Shared memory and locks | [`lock_counter.py`](chapter_06_Python/lock_counter.py) | A race condition on an integer shared among four processes and its correction with a lock |
| Listing 6.6 | 6.4. High-level asynchronous execution with concurrent.futures | [`futures_demo.py`](chapter_06_Python/futures_demo.py) | Submitting tasks of variable duration to a ProcessPoolExecutor and processing the results in order of completion with as_completed |
| Listing 6.7 | 6.5. Selection criteria: CPU-intensive tasks versus I/O operations | [`io_threads.py`](chapter_06_Python/io_threads.py) | I/O-bound tasks: eight simulated downloads, run sequentially and with a pool of eight threads |
| Listing 6.8 | 6.6.1. Computing π with Monte Carlo and a process pool | [`pi_pool.py`](chapter_06_Python/pi_pool.py) | Estimating π with Monte Carlo using a process pool and independent generators |
| Listing 6.9 | 6.6.2. Matrix multiplication by blocks of rows | [`matmul_pool.py`](chapter_06_Python/matmul_pool.py) | Matrix multiplication in pure Python with a process pool, an initializer and cyclic distribution of rows |

### Chapter 7. GPU Programming with CUDA

| Listing | Book section | File | Description |
|---|---|---|---|
| Listing 7.1 | 7.3.3. The first program: hello from the GPU | [`hello_cuda.cu`](chapter_07_CUDA/hello_cuda.cu) | First CUDA program: a kernel executed by 8 threads organised in 2 blocks |
| Listing 7.3 | 7.3.4. Querying the GPU's characteristics | [`gpu_info.cu`](chapter_07_CUDA/gpu_info.cu) | Querying the main characteristics of the GPU |
| Listing 7.4 | 7.4.1. Explicit memory: cudaMalloc and cudaMemcpy | [`vector_add.cu`](chapter_07_CUDA/vector_add.cu) | Adding two vectors of 16 million elements on the GPU, with error checking and separate measurement of the copies and the kernel |
| Listing 7.5 | 7.4.3. Unified memory | [`saxpy_unified.cu`](chapter_07_CUDA/saxpy_unified.cu) | SAXPY with unified memory: the same pointers are used on the CPU and on the GPU |
| Listing 7.6 | 7.6.1. Parallel reduction with shared memory | [`reduction.cu`](chapter_07_CUDA/reduction.cu) | Summing a vector with a tree reduction in shared memory per block and a final sum of the partial results on the CPU |
| Listing 7.7 | 7.6.2. Naive and tiled matrix multiplication | [`matmul_cuda.cu`](chapter_07_CUDA/matmul_cuda.cu) | Product of 1024 × 1024 matrices on the GPU with a naive kernel and a tiled kernel using shared memory, with verification of the results |
| Listing 7.8 | 7.7. CUDA from Python: CuPy and Numba | [`cupy_saxpy.py`](chapter_07_CUDA/cupy_saxpy.py) | SAXPY with NumPy on the CPU and with CuPy on the GPU, with time measurement and verification of the result |
| Listing 7.9 | 7.7. CUDA from Python: CuPy and Numba | [`numba_saxpy.py`](chapter_07_CUDA/numba_saxpy.py) | SAXPY kernel written in Python and compiled for the GPU with Numba |

### Chapter 8. Parallel Computing Labs

| Listing | Book section | File | Description |
|---|---|---|---|
| Listing 8.1 | 8.2.1. Lab 1: Point-to-point communication and measuring latency and bandwidth | [`p1_pingpong.c`](chapter_08_Labs/block_A_MPI/p1_pingpong.c) | Lab 1: measuring latency and bandwidth with a ping-pong between two processes |
| Listing 8.2 | 8.2.2. Lab 2: Matrix operations in distributed memory | [`p2_matrices.c`](chapter_08_Labs/block_A_MPI/p2_matrices.c) | Lab 2: matrix sum, trace and Frobenius norm with an irregular distribution of rows |
| Listing 8.3 | 8.2.3. Lab 3: Parallel dense matrix multiplication and performance analysis | [`p3_matmul_bench.c`](chapter_08_Labs/block_A_MPI/p3_matmul_bench.c) | Lab 3: matrix multiplication with separate measurement of computation and communication |
| Listing 8.4 | 8.2.4. Lab 4: Master-worker scheme with dynamic distribution | [`p4_master_worker.c`](chapter_08_Labs/block_A_MPI/p4_master_worker.c) | Lab 4: counting primes with a master-worker scheme and dynamic assignment of intervals |
| Listing 8.5 | 8.2.5. Lab 5: Heat equation with boundary exchange | [`p5_heat.c`](chapter_08_Labs/block_A_MPI/p5_heat.c) | Lab 5: one-dimensional heat equation with the Jacobi method, boundary exchange and global convergence |
| Listing 8.6 | 8.3.1. Lab 6: Parallel regions, variable scope and race conditions | [`p6_statistics.c`](chapter_08_Labs/block_B_OpenMP/p6_statistics.c) | Lab 6: mean, maximum and histogram of a vector with reduction, critical and atomic |
| Listing 8.7 | 8.3.2. Lab 7: Numerical integration and the speedup curve | [`p7_pi_scaling.c`](chapter_08_Labs/block_B_OpenMP/p7_pi_scaling.c) | Lab 7: speedup and efficiency table for the computation of π with an increasing number of threads |
| Listing 8.8 | 8.3.3. Lab 8: Matrix multiplication, cache locality and scaling | [`p8_matmul_order.c`](chapter_08_Labs/block_B_OpenMP/p8_matmul_order.c) | Lab 8: comparison of the i-j-k and i-k-j loop orders with different numbers of threads |
| Listing 8.9 | 8.3.4. Lab 9: Scheduling irregular loops with the Mandelbrot set | [`p9_mandelbrot.c`](chapter_08_Labs/block_B_OpenMP/p9_mandelbrot.c) | Lab 9: the Mandelbrot set with four different schedules and writing the image in PGM format |
| Listing 8.10 | 8.3.5. Lab 10: Recursive parallelism with tasks: quicksort | [`p10_quicksort.c`](chapter_08_Labs/block_B_OpenMP/p10_quicksort.c) | Lab 10: parallel quicksort with OpenMP tasks and verification of the result |
| Listing 8.11 | 8.4.1. Lab 11: Threads versus processes and the GIL | [`p11_threads_processes.py`](chapter_08_Labs/block_C_Python/p11_threads_processes.py) | Lab 11: CPU-bound and I/O-bound tasks run sequentially, with threads and with processes |
| Listing 8.12 | 8.4.2. Lab 12: The map-reduce pattern for counting words | [`p12_word_count.py`](chapter_08_Labs/block_C_Python/p12_word_count.py) | Lab 12: word count with the map-reduce pattern and a process pool |
| Listing 8.13 | 8.4.3. Lab 13: Monte Carlo in several dimensions | [`p13_hypersphere.py`](chapter_08_Labs/block_C_Python/p13_hypersphere.py) | Lab 13: volume of the 5-dimensional hypersphere by Monte Carlo with a process pool |
| Listing 8.14 | 8.4.4. Lab 14: A three-stage producer-consumer pipeline | [`p14_pipeline.py`](chapter_08_Labs/block_C_Python/p14_pipeline.py) | Lab 14: a three-stage pipeline (generate, filter and accumulate) with processes and bounded queues |
| Listing 8.15 | 8.4.5. Lab 15: Static and dynamic distribution with Mandelbrot in Python | [`p15_mandelbrot.py`](chapter_08_Labs/block_C_Python/p15_mandelbrot.py) | Lab 15: the Mandelbrot set in Python with static and dynamic distribution of rows |
| Listing 8.16 | 8.5.1. Lab 16: First kernel and the cost of copies | [`p16_copies.cu`](chapter_08_Labs/block_D_CUDA/p16_copies.cu) | Lab 16: vector addition with separate measurement of the copies and the kernel for increasing sizes |
| Listing 8.17 | 8.5.2. Lab 17: SAXPY, effective bandwidth and block size | [`p17_saxpy_blocks.cu`](chapter_08_Labs/block_D_CUDA/p17_saxpy_blocks.cu) | Lab 17: SAXPY with different block sizes and calculation of the effective and theoretical bandwidth |
| Listing 8.18 | 8.5.3. Lab 18: Parallel reduction, from atomics to shared memory | [`p18_reduction.cu`](chapter_08_Labs/block_D_CUDA/p18_reduction.cu) | Lab 18: summing a vector with atomic operations, with a reduction in shared memory and with prior accumulation in registers |
| Listing 8.19 | 8.5.4. Lab 19: Matrix product with tiling | [`p19_matmul_tiling.cu`](chapter_08_Labs/block_D_CUDA/p19_matmul_tiling.cu) | Lab 19: naive and tiled matrix product for several sizes, with performance in GFLOP/s |
| Listing 8.20 | 8.5.5. Lab 20: The Mandelbrot set on the GPU | [`p20_mandelbrot.cu`](chapter_08_Labs/block_D_CUDA/p20_mandelbrot.cu) | Lab 20: the Mandelbrot set on the GPU in single and double precision, with comparison against the CPU |

### Chapter 10. Annotated Solutions

| Listing | Book section | File | Description |
|---|---|---|---|
| Listing 10.1 | MPI challenges | [`r1_prefix_mpi.c`](chapter_10_Solutions/challenges_MPI/r1_prefix_mpi.c) | Challenge R1: distributed prefix sum with a local prefix and MPI_Exscan |
| Listing 10.2 | MPI challenges | [`r2_oddeven_mpi.c`](chapter_10_Solutions/challenges_MPI/r2_oddeven_mpi.c) | Challenge R2: distributed odd-even transposition sort with merging and splitting of blocks |
| Listing 10.3 | MPI challenges | [`r3_cannon_mpi.c`](chapter_10_Solutions/challenges_MPI/r3_cannon_mpi.c) | Challenge R3: matrix multiplication with Cannon's algorithm on a q × q grid of processes |
| Listing 10.4 | MPI challenges | [`r4_histogram_mpi.c`](chapter_10_Solutions/challenges_MPI/r4_histogram_mpi.c) | Challenge R4: distributed histogram with broadcast of parameters and reduction of vectors |
| Listing 10.5 | OpenMP challenges | [`r5_prefix_omp.c`](chapter_10_Solutions/challenges_OpenMP/r5_prefix_omp.c) | Challenge R5: two-pass parallel prefix sum with OpenMP |
| Listing 10.6 | OpenMP challenges | [`r6_life_omp.c`](chapter_10_Solutions/challenges_OpenMP/r6_life_omp.c) | Challenge R6: Conway's Game of Life parallelised by rows with OpenMP |
| Listing 10.7 | OpenMP challenges | [`r7_sieve_omp.c`](chapter_10_Solutions/challenges_OpenMP/r7_sieve_omp.c) | Challenge R7: segmented, parallel sieve of Eratosthenes with OpenMP |
| Listing 10.8 | OpenMP challenges | [`r8_max_omp.c`](chapter_10_Solutions/challenges_OpenMP/r8_max_omp.c) | Challenge R8: maximum of a vector and its position with private variables and a critical section |
| Listing 10.9 | Python challenges | [`r9_search_threads.py`](chapter_10_Solutions/challenges_Python/r9_search_threads.py) | Challenge R9: searching for a word in 200 files with a thread pool |
| Listing 10.10 | Python challenges | [`r10_life_pool.py`](chapter_10_Solutions/challenges_Python/r10_life_pool.py) | Challenge R10: Game of Life by strips with a process pool and halo rows |
| Listing 10.11 | Python challenges | [`r11_primes_dynamic.py`](chapter_10_Solutions/challenges_Python/r11_primes_dynamic.py) | Challenge R11: prime counting with imap_unordered and a progress bar |
| Listing 10.12 | Python challenges | [`r12_matrices_numpy.py`](chapter_10_Solutions/challenges_Python/r12_matrices_numpy.py) | Challenge R12: matrix multiplication in pure Python with Pool and with NumPy |
| Listing 10.13 | CUDA challenges | [`r13_histogram_cuda.cu`](chapter_10_Solutions/challenges_CUDA/r13_histogram_cuda.cu) | Challenge R13: 256-bin histogram with atomics in global memory and with local histograms in shared memory |
| Listing 10.14 | CUDA challenges | [`r14_life_cuda.cu`](chapter_10_Solutions/challenges_CUDA/r14_life_cuda.cu) | Challenge R14: Game of Life with one thread per cell, two grids and pointer swapping |
| Listing 10.15 | CUDA challenges | [`r15_pi_cuda.cu`](chapter_10_Solutions/challenges_CUDA/r15_pi_cuda.cu) | Challenge R15: Monte Carlo estimation of π with one generator per thread and per-block reduction |

### Appendix. Installation and Environment Setup Guide

| Listing | Book section | File | Description |
|---|---|---|---|
| Listing A.2 | A.3.2. OpenMP project | [`CMakeLists.txt`](appendix_Environments/clion_openmp/CMakeLists.txt) | CMakeLists.txt for an OpenMP project in CLion (OpenMP_Examples is the name of the project and of the executable) |
| Listing A.3 | A.3.3. MPI project | [`CMakeLists.txt`](appendix_Environments/clion_mpi/CMakeLists.txt) | CMakeLists.txt for an MPI project in CLion (for C++, MPI::MPI_C is replaced by MPI::MPI_CXX) |
| Listing A.4 | A.4. Verifying the installation | [`check_environment.py`](appendix_Environments/check_environment.py) | Python environment check program: it checks the version, the number of cores, process creation and the optional presence of NumPy |

## Requirements

- **MPI:** MS-MPI 10.1.3 on Windows (both installers, msmpisetup.exe and msmpisdk.msi) or Open MPI / MPICH on Linux and macOS.
- **OpenMP:** any modern C compiler: gcc / MinGW-w64 (`-fopenmp`), Visual Studio (`/openmp:llvm`) or CLion 2026.1.
- **Python:** Python 3.8 or later; standard library only (NumPy is optional in Challenge R12).
- **CUDA:** a Google account to use Google Colab with a Tesla T4 GPU; or your own NVIDIA GPU with the CUDA Toolkit.

All the programs have been run and verified; the CUDA ones on a Google Colab Tesla T4 with CUDA 13.0.

A Spanish edition of the book, *Introducción a la Computación Paralela*, has its own repository: [introduccion-computacion-paralela](https://github.com/FernandoM-Parallel-Computing/introduccion-computacion-paralela).

## Licence

The code in this repository is distributed under the [MIT licence](LICENSE): it may be used, modified and redistributed freely, provided its authorship is acknowledged. The text and figures of the book are not part of the repository and are protected by the copyright of the work.

---
© 2026 Dr. Fernando J. Moutinho. Code accompanying the book *Introduction to Parallel Computing*.
