/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 10. Annotated Solutions
   Section: MPI challenges
   Listing 10.1 (repository: introduction-parallel-computing) */

/* r1_prefix_mpi.c - Challenge 1: prefix (cumulative) sum of a distributed
   vector. Each process: local prefix + offset with MPI_Exscan */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#define NLOC 5                         /* elements per process */

int main(int argc, char *argv[])
{
    int rank, p;
    long v[NLOC], local_sum = 0, offset = 0;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    for (int i = 0; i < NLOC; i++) v[i] = rank * NLOC + i + 1;  /* 1,2,3.. */

    /* 1. Local prefix and total sum of the block */
    for (int i = 1; i < NLOC; i++) v[i] += v[i - 1];
    local_sum = v[NLOC - 1];

    /* 2. Sum of the previous blocks (process 0 receives nothing) */
    MPI_Exscan(&local_sum, &offset, 1, MPI_LONG, MPI_SUM,
               MPI_COMM_WORLD);
    if (rank == 0) offset = 0;

    /* 3. Correct the local prefix */
    for (int i = 0; i < NLOC; i++) v[i] += offset;

    long last = rank * NLOC + NLOC;            /* last global index */
    printf("P%d: prefix[%ld] = %ld (expected %ld)\n",
           rank, last, v[NLOC - 1], last * (last + 1) / 2);
    MPI_Finalize();
    return 0;
}
