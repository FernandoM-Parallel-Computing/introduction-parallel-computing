/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 8. Parallel Computing Labs
   Section: 8.2.5. Lab 5: Heat equation with boundary exchange
   Listing 8.5 (repository: introduction-parallel-computing) */

/* p5_heat.c - Lab 5: 1D heat equation (Jacobi method) with exchange
   of ghost cells (halo) and a global stopping criterion */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

int main(int argc, char *argv[])
{
    int rank, p, N = (argc > 1) ? atoi(argv[1]) : 400;   /* total points */
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    int nloc = N / p + (rank < N % p);     /* points of this process */
    double *u = calloc(nloc + 2, sizeof(double));   /* +2 ghost cells */
    double *un = calloc(nloc + 2, sizeof(double));
    int left = (rank > 0) ? rank - 1 : -1;
    int right = (rank < p - 1) ? rank + 1 : -1;
    if (rank == 0)     u[0] = un[0] = 100.0;          /* hot end */
    if (rank == p - 1) u[nloc + 1] = un[nloc + 1] = 0.0;  /* cold end */

    double diff = 1.0;
    int it = 0;
    while (diff > 1e-4 && it < 500000) {
        /* 1. exchange boundaries with the neighbours (if they exist) */
        if (left >= 0)
            MPI_Sendrecv(&u[1], 1, MPI_DOUBLE, left, 0, &u[0], 1, MPI_DOUBLE,
                         left, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (right >= 0)
            MPI_Sendrecv(&u[nloc], 1, MPI_DOUBLE, right, 0, &u[nloc + 1], 1,
                         MPI_DOUBLE, right, 0, MPI_COMM_WORLD,
                         MPI_STATUS_IGNORE);
        /* 2. Jacobi update and maximum local difference */
        double dloc = 0.0;
        for (int i = 1; i <= nloc; i++) {
            un[i] = 0.5 * (u[i - 1] + u[i + 1]);
            dloc = fmax(dloc, fabs(un[i] - u[i]));
        }
        for (int i = 1; i <= nloc; i++) u[i] = un[i];
        /* 3. every 100 iterations, check global convergence */
        if (++it % 100 == 0)
            MPI_Allreduce(&dloc, &diff, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    }
    if (rank == 0)
        printf("p = %d: %d iterations, final difference %.1e, u[1] = %.3f\n",
               p, it, diff, u[1]);
    free(u); free(un);
    MPI_Finalize();
    return 0;
}
