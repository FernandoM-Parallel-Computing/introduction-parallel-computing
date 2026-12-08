/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 8. Parallel Computing Labs
   Section: 8.2.1. Lab 1: Point-to-point communication and measuring
     latency and bandwidth
   Listing 8.1 (repository: introduction-parallel-computing) */

/* p1_pingpong.c - Lab 1: latency and bandwidth with a ping-pong */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#define REPS 200

int main(int argc, char *argv[])
{
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2) {
        if (rank == 0) printf("This lab is run with 2 processes\n");
        MPI_Finalize();
        return 1;
    }
    char *buf = malloc(1 << 22);                     /* up to 4 MB */
    if (rank == 0) printf("%10s %14s %14s\n", "bytes", "time (us)", "MB/s");

    for (int m = 1; m <= (1 << 22); m *= 4) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        for (int r = 0; r < REPS; r++) {
            if (rank == 0) {                         /* ping */
                MPI_Send(buf, m, MPI_CHAR, 1, 0, MPI_COMM_WORLD);
                MPI_Recv(buf, m, MPI_CHAR, 1, 0, MPI_COMM_WORLD,
                         MPI_STATUS_IGNORE);
            } else {                                 /* pong */
                MPI_Recv(buf, m, MPI_CHAR, 0, 0, MPI_COMM_WORLD,
                         MPI_STATUS_IGNORE);
                MPI_Send(buf, m, MPI_CHAR, 0, 0, MPI_COMM_WORLD);
            }
        }
        double t = (MPI_Wtime() - t0) / (2.0 * REPS);   /* one way only */
        if (rank == 0)
            printf("%10d %14.2f %14.1f\n", m, t * 1e6, m / t / 1e6);
    }
    free(buf);
    MPI_Finalize();
    return 0;
}
