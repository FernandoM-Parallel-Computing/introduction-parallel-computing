/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 4. Message-Passing Programming: MPI
   Section: 4.5.2. Prevention techniques
   Listing 4.9 (repository: introduction-parallel-computing) */

/* deadlock.c - Exchange between P0 and P1: version made safe by ordering */
#include <stdio.h>
#include <mpi.h>
#define N 100000          /* large message: MPI_Send may block */

static double a[N], b[N];

int main(int argc, char *argv[])
{
    int rank, other;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    other = 1 - rank;                      /* run with 2 processes */
    for (int i = 0; i < N; i++) a[i] = rank;

    /* WRONG (may deadlock): both send first and then receive
       MPI_Send(a, N, MPI_DOUBLE, other, 0, MPI_COMM_WORLD);
       MPI_Recv(b, N, MPI_DOUBLE, other, 0, MPI_COMM_WORLD,
                MPI_STATUS_IGNORE); */

    if (rank == 0) {                       /* RIGHT: asymmetric order */
        MPI_Send(a, N, MPI_DOUBLE, other, 0, MPI_COMM_WORLD);
        MPI_Recv(b, N, MPI_DOUBLE, other, 0, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
    } else {
        MPI_Recv(b, N, MPI_DOUBLE, other, 0, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
        MPI_Send(a, N, MPI_DOUBLE, other, 0, MPI_COMM_WORLD);
    }
    printf("P%d received data from P%d: b[0] = %.0f\n", rank, other, b[0]);
    MPI_Finalize();
    return 0;
}
