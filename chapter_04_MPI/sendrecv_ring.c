/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 4. Message-Passing Programming: MPI
   Section: 4.5.2. Prevention techniques
   Listing 4.10 (repository: introduction-parallel-computing) */

/* sendrecv_ring.c - Safe circular shift with MPI_Sendrecv */
#include <stdio.h>
#include <mpi.h>

int main(int argc, char *argv[])
{
    int rank, size, received;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int right = (rank + 1) % size;              /* neighbour I send to */
    int left  = (rank - 1 + size) % size;       /* neighbour I receive from */
    int value = 100 + rank;

    /* Combined send and receive: MPI avoids the deadlock */
    MPI_Sendrecv(&value,    1, MPI_INT, right, 0,
                 &received, 1, MPI_INT, left,  0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    printf("P%d: sent %d to P%d and received %d from P%d\n",
           rank, value, right, received, left);
    MPI_Finalize();
    return 0;
}
