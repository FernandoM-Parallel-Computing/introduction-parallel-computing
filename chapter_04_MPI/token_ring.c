/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 4. Message-Passing Programming: MPI
   Section: 4.7.1. Token passing in a ring
   Listing 4.11 (repository: introduction-parallel-computing) */

/* token_ring.c - A token travels around the ring of processes several times */
#include <stdio.h>
#include <mpi.h>
#define ROUNDS 3

int main(int argc, char *argv[])
{
    int rank, size, token = 0;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int next = (rank + 1) % size, prev = (rank - 1 + size) % size;

    double t0 = MPI_Wtime();
    for (int v = 0; v < ROUNDS; v++) {
        if (rank == 0) {
            token++;                                 /* P0 starts the round */
            MPI_Send(&token, 1, MPI_INT, next, 0, MPI_COMM_WORLD);
            MPI_Recv(&token, 1, MPI_INT, prev, 0, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
            printf("Round %d completed: token = %d\n", v + 1, token);
        } else {
            MPI_Recv(&token, 1, MPI_INT, prev, 0, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
            token++;                                 /* each process adds 1 */
            MPI_Send(&token, 1, MPI_INT, next, 0, MPI_COMM_WORLD);
        }
    }
    double t = MPI_Wtime() - t0;
    if (rank == 0)
        printf("%d rounds in %.6f s (%.2f us per message)\n",
               ROUNDS, t, 1e6 * t / (ROUNDS * size));
    MPI_Finalize();
    return 0;
}
