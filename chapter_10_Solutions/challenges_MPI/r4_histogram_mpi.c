/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 10. Annotated Solutions
   Section: MPI challenges
   Listing 10.4 (repository: introduction-parallel-computing) */

/* r4_histogram_mpi.c - Challenge 4: distributed histogram. Each process
   generates its data and computes a local histogram; Reduce adds them up. */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#define BINS 8

int main(int argc, char *argv[])
{
    int rank, p;
    long n_total = 0, local[BINS] = {0}, global[BINS];
    double minimum = 0.0, maximum = 0.0;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    if (rank == 0) { n_total = 8000000; minimum = 0.0; maximum = 1.0; }
    /* 1. Broadcast the parameters of the histogram */
    MPI_Bcast(&n_total, 1, MPI_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&minimum, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&maximum, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    /* 2. Each process generates and classifies its part (mean of 2 uniforms) */
    long n_loc = n_total / p + (rank < n_total % p);
    srand(1000 + rank);
    double width = (maximum - minimum) / BINS;
    for (long i = 0; i < n_loc; i++) {
        double u1 = (double)rand() / RAND_MAX, u2 = (double)rand() / RAND_MAX;
        double x = 0.5 * (u1 + u2);
        int c = (int)((x - minimum) / width);
        if (c == BINS) c = BINS - 1;
        local[c]++;
    }
    /* 3. Add up the local histograms element by element */
    MPI_Reduce(local, global, BINS, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        long sum = 0;
        for (int c = 0; c < BINS; c++) {
            printf("[%.3f, %.3f) %8ld ", minimum + c * width,
                   minimum + (c + 1) * width, global[c]);
            for (long k = 0; k < global[c] * 60 / n_total; k++) putchar('#');
            putchar('\n');
            sum += global[c];
        }
        printf("Total: %ld values (expected %ld)\n", sum, n_total);
    }
    MPI_Finalize();
    return 0;
}
