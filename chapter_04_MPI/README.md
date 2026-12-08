# Chapter 4. Message-Passing Programming: MPI

MPI programs in C. They require an MPI implementation: MS-MPI on Windows (msmpisetup.exe and msmpisdk.msi) or Open MPI / MPICH on Linux and macOS (Appendix, Sections A.1–A.3).

| Listing | Book section | File | Description |
|---|---|---|---|
| Listing 4.1 | 4.2. Structure of an MPI program in C and the six essential routines | [`hello_mpi.c`](hello_mpi.c) | "Hello world" program in MPI: each process reports its rank, the total number of processes and the host it is running on |
| Listing 4.6 | 4.2.3. Point-to-point send and receive | [`point_to_point.c`](point_to_point.c) | Point-to-point communication: process 0 sends a vector of eight numbers to process 1 |
| Listing 4.7 | 4.3.3. The MPI_Status structure | [`any_source.c`](any_source.c) | Receiving with wildcards: process 0 collects the results in the order in which the workers finish and identifies the sender through MPI_Status |
| Listing 4.8 | 4.4.2. Non-blocking operations | [`nonblocking.c`](nonblocking.c) | Non-blocking exchange of boundary values with the neighbours in a ring, overlapped with the computation of the interior of the vector |
| Listing 4.9 | 4.5.2. Prevention techniques | [`deadlock.c`](deadlock.c) | Exchanging large messages between two processes: the commented-out version can deadlock; the version with asymmetric ordering is always safe |
| Listing 4.10 | 4.5.2. Prevention techniques | [`sendrecv_ring.c`](sendrecv_ring.c) | Circular shift without risk of deadlock using MPI_Sendrecv |
| Listing 4.11 | 4.7.1. Token passing in a ring | [`token_ring.c`](token_ring.c) | Passing a token around a ring of processes and measuring the average latency per message |
| Listing 4.12 | 4.7.2. Computing π by numerical integration | [`pi_mpi.c`](pi_mpi.c) | Parallel computation of π with MPI_Bcast and MPI_Reduce |
| Listing 4.13 | 4.7.3. Summing a vector with irregular block distribution | [`sum_scatterv.c`](sum_scatterv.c) | Distributing a vector of arbitrary length with MPI_Scatterv and computing the global sum with MPI_Reduce |
| Listing 4.14 | 4.7.4. Matrix–vector product | [`matvec_mpi.c`](matvec_mpi.c) | Product of an 8 × 8 matrix by a vector with row distribution, broadcast of the vector and gathering with MPI_Allgather |
| Listing 4.15 | 4.7.5. Dense matrix multiplication | [`matmul_mpi.c`](matmul_mpi.c) | Dense matrix multiplication with row distribution, broadcast of B and time measurement with MPI_Wtime |

## How to compile and run

**hello_mpi.c**
```
Linux / macOS: mpicc -O2 hello_mpi.c -o hello_mpi && mpiexec -n 4 ./hello_mpi
Windows (MinGW + MS-MPI): gcc hello_mpi.c -o hello_mpi.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 4 hello_mpi.exe
```

**point_to_point.c**
```
Linux / macOS: mpicc -O2 point_to_point.c -o point_to_point && mpiexec -n 4 ./point_to_point
Windows (MinGW + MS-MPI): gcc point_to_point.c -o point_to_point.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 4 point_to_point.exe
```

**any_source.c**
```
Linux / macOS: mpicc -O2 any_source.c -o any_source && mpiexec -n 4 ./any_source
Windows (MinGW + MS-MPI): gcc any_source.c -o any_source.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 4 any_source.exe
```

**nonblocking.c**
```
Linux / macOS: mpicc -O2 nonblocking.c -o nonblocking && mpiexec -n 4 ./nonblocking
Windows (MinGW + MS-MPI): gcc nonblocking.c -o nonblocking.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 4 nonblocking.exe
```

**deadlock.c**
```
Linux / macOS: mpicc -O2 deadlock.c -o deadlock && mpiexec -n 2 ./deadlock
Windows (MinGW + MS-MPI): gcc deadlock.c -o deadlock.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 2 deadlock.exe
```

**sendrecv_ring.c**
```
Linux / macOS: mpicc -O2 sendrecv_ring.c -o sendrecv_ring && mpiexec -n 4 ./sendrecv_ring
Windows (MinGW + MS-MPI): gcc sendrecv_ring.c -o sendrecv_ring.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 4 sendrecv_ring.exe
```

**token_ring.c**
```
Linux / macOS: mpicc -O2 token_ring.c -o token_ring && mpiexec -n 4 ./token_ring
Windows (MinGW + MS-MPI): gcc token_ring.c -o token_ring.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 4 token_ring.exe
```

**pi_mpi.c**
```
Linux / macOS: mpicc -O2 pi_mpi.c -o pi_mpi && mpiexec -n 4 ./pi_mpi
Windows (MinGW + MS-MPI): gcc pi_mpi.c -o pi_mpi.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 4 pi_mpi.exe
```

**sum_scatterv.c**
```
Linux / macOS: mpicc -O2 sum_scatterv.c -o sum_scatterv && mpiexec -n 4 ./sum_scatterv
Windows (MinGW + MS-MPI): gcc sum_scatterv.c -o sum_scatterv.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 4 sum_scatterv.exe
```

**matvec_mpi.c**
```
Linux / macOS: mpicc -O2 matvec_mpi.c -o matvec_mpi && mpiexec -n 4 ./matvec_mpi
Windows (MinGW + MS-MPI): gcc matvec_mpi.c -o matvec_mpi.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 4 matvec_mpi.exe
```

**matmul_mpi.c**
```
Linux / macOS: mpicc -O2 matmul_mpi.c -o matmul_mpi && mpiexec -n 4 ./matmul_mpi
Windows (MinGW + MS-MPI): gcc matmul_mpi.c -o matmul_mpi.exe -I"%MSMPI_INC%" -L"%MSMPI_LIB64%" -lmsmpi && mpiexec -n 4 matmul_mpi.exe
```

> The Windows commands are for the Command Prompt (cmd). For Visual Studio, see Section 4.2.2 of the book; for CLion, Section A.3.3 of the Appendix. With Open MPI, if more processes than cores are requested, add `--oversubscribe`.
