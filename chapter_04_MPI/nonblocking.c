/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 4. Message-Passing Programming: MPI
   Section: 4.4.2. Non-blocking operations
   Listing 4.8 (repository: introduction-parallel-computing) */

/* nonblocking.c - Neighbour exchange overlapping computation and messages */
#include <stdio.h>
#include <mpi.h>
#define N 1000000

static double local[N];

int main(int argc, char *argv[])
{
    int rank, size;
    double from_left, from_right, sum = 0.0;
    MPI_Request req[4];

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int left = (rank - 1 + size) % size, right = (rank + 1) % size;
    for (int i = 0; i < N; i++) local[i] = rank + 1.0;

    /* 1. Start the receives and sends of the boundary values */
    MPI_Irecv(&from_left,  1, MPI_DOUBLE, left,  0, MPI_COMM_WORLD, &req[0]);
    MPI_Irecv(&from_right, 1, MPI_DOUBLE, right, 1, MPI_COMM_WORLD, &req[1]);
    MPI_Isend(&local[0],     1, MPI_DOUBLE, left,  1, MPI_COMM_WORLD, &req[2]);
    MPI_Isend(&local[N - 1], 1, MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &req[3]);

    /* 2. Interior computation, independent of the neighbours (overlap) */
    for (int i = 1; i < N - 1; i++) sum += local[i];

    /* 3. Wait for the four operations to complete */
    MPI_Waitall(4, req, MPI_STATUSES_IGNORE);
    sum += from_left + from_right;  /* now the data can be used */

    printf("P%d: interior sum + boundaries = %.1f\n", rank, sum);
    MPI_Finalize();
    return 0;
}
