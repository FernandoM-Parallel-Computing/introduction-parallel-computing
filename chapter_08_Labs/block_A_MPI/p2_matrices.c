/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 8. Parallel Computing Labs
   Section: 8.2.2. Lab 2: Matrix operations in distributed memory
   Listing 8.2 (repository: introduction-parallel-computing) */

/* p2_matrices.c - Lab 2: matrix sum, trace and norm in distributed
   memory with a distribution in blocks of rows of arbitrary size */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

int main(int argc, char *argv[])
{
    int rank, p, n = (argc > 1) ? atoi(argv[1]) : 1000;
    double *A = NULL, *B = NULL, *C = NULL;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    int *counts = malloc(p * sizeof(int)), *displs = malloc(p * sizeof(int));
    for (int r = 0, r0 = 0; r < p; r++) {          /* rows per process */
        int rows = n / p + (r < n % p);
        counts[r] = rows * n;  displs[r] = r0 * n;  r0 += rows;
    }
    int first_row = displs[rank] / n, nloc = counts[rank];
    if (rank == 0) {
        A = malloc((size_t)n * n * sizeof(double));
        B = malloc((size_t)n * n * sizeof(double));
        C = malloc((size_t)n * n * sizeof(double));
        for (long k = 0; k < (long)n * n; k++) { A[k] = k % n; B[k] = 1.0; }
    }
    double *a = malloc(nloc * sizeof(double));
    double *b = malloc(nloc * sizeof(double));
    MPI_Scatterv(A, counts, displs, MPI_DOUBLE, a, nloc, MPI_DOUBLE, 0,
                 MPI_COMM_WORLD);
    MPI_Scatterv(B, counts, displs, MPI_DOUBLE, b, nloc, MPI_DOUBLE, 0,
                 MPI_COMM_WORLD);

    double trace_loc = 0.0, frob_loc = 0.0, trace, frob;
    for (int k = 0; k < nloc; k++) {
        a[k] += b[k];                              /* C = A + B (in a) */
        frob_loc += a[k] * a[k];
        int i = first_row + k / n, j = k % n;      /* global indices */
        if (i == j) trace_loc += a[k];
    }
    MPI_Reduce(&trace_loc, &trace, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Allreduce(&frob_loc, &frob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Gatherv(a, nloc, MPI_DOUBLE, C, counts, displs, MPI_DOUBLE, 0,
                MPI_COMM_WORLD);

    if (rank == 0)
        printf("n = %d, p = %d: trace(C) = %.0f (expected %.0f), "
               "||C||_F = %.4e, C[n-1][n-1] = %.0f\n",
               n, p, trace, n * (n - 1) / 2.0 + n, sqrt(frob),
               C[(long)n * n - 1]);
    free(a); free(b); free(counts); free(displs); free(A); free(B); free(C);
    MPI_Finalize();
    return 0;
}
