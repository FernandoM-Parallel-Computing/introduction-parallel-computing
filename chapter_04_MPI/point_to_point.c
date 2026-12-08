/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 4. Message-Passing Programming: MPI
   Section: 4.2.3. Point-to-point send and receive
   Listing 4.6 (repository: introduction-parallel-computing) */

/* point_to_point.c - Process 0 sends a vector to process 1 */
#include <stdio.h>
#include <mpi.h>
#define N 8

int main(int argc, char *argv[])
{
    int rank, size, received;
    double v[N];
    MPI_Status status;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size < 2) {
        if (rank == 0) printf("Run with at least 2 processes\n");
        MPI_Finalize();
        return 1;
    }
    if (rank == 0) {
        for (int i = 0; i < N; i++) v[i] = 1.5 * i;
        /* destination: process 1; tag: 99 */
        MPI_Send(v, N, MPI_DOUBLE, 1, 99, MPI_COMM_WORLD);
        printf("P0: sent %d values to process 1\n", N);
    } else if (rank == 1) {
        MPI_Recv(v, N, MPI_DOUBLE, 0, 99, MPI_COMM_WORLD, &status);
        MPI_Get_count(&status, MPI_DOUBLE, &received);
        printf("P1: received %d values from P%d (tag %d); v[%d] = %.1f\n",
               received, status.MPI_SOURCE, status.MPI_TAG, N - 1, v[N - 1]);
    }
    MPI_Finalize();
    return 0;
}
