# Chapter 5. Shared-Memory Programming: OpenMP

OpenMP programs in C. A compiler with OpenMP support is enough: gcc/MinGW-w64 (-fopenmp), Visual Studio (/openmp:llvm) or CLion 2026.1. The number of threads is chosen with the OMP_NUM_THREADS variable.

| Listing | Book section | File | Description |
|---|---|---|---|
| Listing 5.1 | 5.1.3. Directives, clauses and compilation | [`hello_omp.c`](hello_omp.c) | First parallel region: each thread in the team prints its identifier and the size of the team |
| Listing 5.3 | 5.2.1. Shared and private variables | [`scope.c`](scope.c) | Behaviour of shared, private and firstprivate variables in a four-thread parallel region |
| Listing 5.4 | 5.2.2. Race conditions | [`race.c`](race.c) | A race condition in a shared histogram and two ways of fixing it: atomic for scattered updates and reduction for accumulating a scalar |
| Listing 5.5 | 5.3.1. The for construct | [`saxpy_omp.c`](saxpy_omp.c) | Parallel SAXPY operation and time measurement with different numbers of threads |
| Listing 5.6 | 5.3.2. The sections construct | [`sections.c`](sections.c) | Three independent computations on the same vector executed as parallel sections |
| Listing 5.7 | 5.4.1. The schedule clause | [`scheduling.c`](scheduling.c) | Comparison of the static, cyclic static, dynamic and guided schedules on a loop with iterations of increasing cost |
| Listing 5.8 | 5.4.2. Synchronisation directives | [`synchronization.c`](synchronization.c) | Comparing the cost of critical, atomic and reduction for updating a shared counter |
| Listing 5.9 | 5.5. Runtime routines and environment variables | [`environment.c`](environment.c) | Querying the runtime environment and the effect of the different ways of setting the number of threads |
| Listing 5.10 | 5.6. Task parallelism: task and taskwait | [`tasks.c`](tasks.c) | Recursive divide-and-conquer sum parallelised with OpenMP tasks |
| Listing 5.11 | 5.7.1. Computing π with the Monte Carlo method | [`pi_montecarlo.c`](pi_montecarlo.c) | Estimating π with Monte Carlo, with a private random number generator in each thread and a reduction of the counter |
| Listing 5.12 | 5.7.2. Matrix multiplication | [`matmul_omp.c`](matmul_omp.c) | Matrix multiplication with parallel for over the outer loop and measurement of performance in GFLOPS for 1, 2, 4… threads |

## How to compile and run

**hello_omp.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp hello_omp.c -o hello_omp && ./hello_omp
Visual Studio (console): cl /O2 /openmp:llvm hello_omp.c && hello_omp.exe
```

**scope.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp scope.c -o scope && ./scope
Visual Studio (console): cl /O2 /openmp:llvm scope.c && scope.exe
```

**race.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp race.c -o race && ./race
Visual Studio (console): cl /O2 /openmp:llvm race.c && race.exe
```

**saxpy_omp.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp saxpy_omp.c -o saxpy_omp && ./saxpy_omp
Visual Studio (console): cl /O2 /openmp:llvm saxpy_omp.c && saxpy_omp.exe
```

**sections.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp sections.c -o sections -lm && ./sections
Visual Studio (console): cl /O2 /openmp:llvm sections.c && sections.exe
```

**scheduling.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp scheduling.c -o scheduling -lm && ./scheduling
Visual Studio (console): cl /O2 /openmp:llvm scheduling.c && scheduling.exe
```

**synchronization.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp synchronization.c -o synchronization && ./synchronization
Visual Studio (console): cl /O2 /openmp:llvm synchronization.c && synchronization.exe
```

**environment.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp environment.c -o environment && ./environment
Visual Studio (console): cl /O2 /openmp:llvm environment.c && environment.exe
```

**tasks.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp tasks.c -o tasks && ./tasks
Visual Studio (console): cl /O2 /openmp:llvm tasks.c && tasks.exe
```

**pi_montecarlo.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp pi_montecarlo.c -o pi_montecarlo && ./pi_montecarlo
Visual Studio (console): cl /O2 /openmp:llvm pi_montecarlo.c && pi_montecarlo.exe
```

**matmul_omp.c**
```
Linux / macOS / MinGW: gcc -O2 -fopenmp matmul_omp.c -o matmul_omp && ./matmul_omp
Visual Studio (console): cl /O2 /openmp:llvm matmul_omp.c && matmul_omp.exe
```
