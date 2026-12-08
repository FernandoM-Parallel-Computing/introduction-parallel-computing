/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 4. Message-Passing Programming: MPI
   Section: 4.7.2. Computing π by numerical integration
   Listing 4.12 (repository: introduction-parallel-computing) */

/* pi_mpi.c - Computing pi by numerical integration with Bcast and Reduce */
#include <stdio.h>
#include <mpi.h>

int main(int argc, char *argv[])
{
    int rank, size;
    long n = 0;
    double pi_local = 0.0, pi = 0.0;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (rank == 0) n = 100000000L;                 /* number of rectangles */
    MPI_Bcast(&n, 1, MPI_LONG, 0, MPI_COMM_WORLD); /* everyone knows n */

    double t0 = MPI_Wtime();
    double h = 1.0 / (double)n;
    for (long i = rank; i < n; i += size) {        /* cyclic distribution */
        double x = h * ((double)i + 0.5);          /* midpoint */
        pi_local += 4.0 / (1.0 + x * x);
    }
    pi_local *= h;

    MPI_Reduce(&pi_local, &pi, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    double t = MPI_Wtime() - t0;

    if (rank == 0)
        printf("pi ~ %.12f  (error %.2e)  with %d processes in %.3f s\n",
               pi, pi - 3.141592653589793, size, t);
    MPI_Finalize();
    return 0;
}
