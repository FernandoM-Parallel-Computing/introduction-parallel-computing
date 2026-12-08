/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 4. Message-Passing Programming: MPI
   Section: 4.7.4. Matrix–vector product
   Listing 4.14 (repository: introduction-parallel-computing) */

/* matvec_mpi.c - Product y = A*x with A distributed in blocks of rows */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#define N 8               /* N must be a multiple of the number of processes */

int main(int argc, char *argv[])
{
    int rank, size;
    double A[N * N], x[N], y[N];
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int rows = N / size;                          /* rows per process */
    double *A_loc = malloc(rows * N * sizeof(double));
    double *y_loc = malloc(rows * sizeof(double));

    if (rank == 0)
        for (int i = 0; i < N; i++) {
            x[i] = 1.0;
            for (int j = 0; j < N; j++) A[i * N + j] = i + j;
        }
    /* 1. Distribute blocks of rows of A and broadcast the whole vector x */
    MPI_Scatter(A, rows * N, MPI_DOUBLE, A_loc, rows * N, MPI_DOUBLE,
                0, MPI_COMM_WORLD);
    MPI_Bcast(x, N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /* 2. Each process computes its rows of the result */
    for (int i = 0; i < rows; i++) {
        y_loc[i] = 0.0;
        for (int j = 0; j < N; j++) y_loc[i] += A_loc[i * N + j] * x[j];
    }
    /* 3. Gather the whole vector y in every process */
    MPI_Allgather(y_loc, rows, MPI_DOUBLE, y, rows, MPI_DOUBLE,
                  MPI_COMM_WORLD);

    if (rank == 0) {
        printf("y = [");
        for (int i = 0; i < N; i++) printf(" %.0f", y[i]);
        printf(" ]\n");
    }
    free(A_loc); free(y_loc);
    MPI_Finalize();
    return 0;
}
