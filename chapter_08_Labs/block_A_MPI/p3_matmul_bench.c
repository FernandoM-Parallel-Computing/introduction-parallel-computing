/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 8. Parallel Computing Labs
   Section: 8.2.3. Lab 3: Parallel dense matrix multiplication and
     performance analysis
   Listing 8.3 (repository: introduction-parallel-computing) */

/* p3_matmul_bench.c - Lab 3: matrix multiplication and measurement of
   the speedup, separating computation time and communication time */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char *argv[])
{
    int rank, p, n = (argc > 1) ? atoi(argv[1]) : 600;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    int *counts = malloc(p * sizeof(int)), *displs = malloc(p * sizeof(int));
    for (int r = 0, r0 = 0; r < p; r++) {
        int f = n / p + (r < n % p);
        counts[r] = f * n;  displs[r] = r0 * n;  r0 += f;
    }
    int f = counts[rank] / n;
    double *A = NULL, *C = NULL, *B = malloc((size_t)n * n * sizeof(double));
    double *a = malloc(counts[rank] * sizeof(double));
    double *c = calloc(counts[rank], sizeof(double));
    if (rank == 0) {
        A = malloc((size_t)n * n * sizeof(double));
        C = malloc((size_t)n * n * sizeof(double));
        for (long k = 0; k < (long)n * n; k++) { A[k] = 1.0; B[k] = 2.0; }
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    MPI_Scatterv(A, counts, displs, MPI_DOUBLE, a, counts[rank], MPI_DOUBLE, 0,
                 MPI_COMM_WORLD);
    MPI_Bcast(B, n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double t1 = MPI_Wtime();
    for (int i = 0; i < f; i++)
        for (int k = 0; k < n; k++) {
            double aik = a[i * n + k];
            for (int j = 0; j < n; j++) c[i * n + j] += aik * B[k * n + j];
        }
    double t2 = MPI_Wtime();
    MPI_Gatherv(c, counts[rank], MPI_DOUBLE, C, counts, displs, MPI_DOUBLE, 0,
                MPI_COMM_WORLD);
    double t3 = MPI_Wtime();

    double tcomp = t2 - t1, tmax;                 /* slowest computation */
    MPI_Reduce(&tcomp, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0)
        printf("n=%d p=%d total=%.3f s computation=%.3f s communication=%.3f s "
               "C[0]=%.0f (expected %d)\n", n, p, t3 - t0, tmax,
               (t3 - t0) - tmax, C[0], 2 * n);
    free(a); free(c); free(B); free(counts); free(displs); free(A); free(C);
    MPI_Finalize();
    return 0;
}
