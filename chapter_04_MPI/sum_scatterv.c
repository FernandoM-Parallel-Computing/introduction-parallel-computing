/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 4. Message-Passing Programming: MPI
   Section: 4.7.3. Summing a vector with irregular block distribution
   Listing 4.13 (repository: introduction-parallel-computing) */

/* sum_scatterv.c - Sum of a vector distributed in blocks with Scatterv */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char *argv[])
{
    int rank, size, n = 1000003;            /* n is not a multiple of p */
    double *v = NULL;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int *counts = malloc(size * sizeof(int));
    int *displs = malloc(size * sizeof(int));
    for (int r = 0, start = 0; r < size; r++) { /* balanced blocks */
        counts[r] = n / size + (r < n % size ? 1 : 0);
        displs[r] = start;
        start += counts[r];
    }
    if (rank == 0) {                              /* only P0 holds the vector */
        v = malloc(n * sizeof(double));
        for (int i = 0; i < n; i++) v[i] = 1.0 / (i + 1.0);
    }
    double *chunk = malloc(counts[rank] * sizeof(double));
    MPI_Scatterv(v, counts, displs, MPI_DOUBLE, chunk, counts[rank], MPI_DOUBLE,
                 0, MPI_COMM_WORLD);

    double partial = 0.0, total = 0.0;
    for (int i = 0; i < counts[rank]; i++) partial += chunk[i];
    MPI_Reduce(&partial, &total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    printf("P%d: %d elements, partial sum = %.6f\n",
           rank, counts[rank], partial);
    if (rank == 0) printf("Total sum (harmonic series H_n) = %.6f\n", total);
    free(chunk); free(counts); free(displs); free(v);
    MPI_Finalize();
    return 0;
}
