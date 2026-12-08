/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 4. Message-Passing Programming: MPI
   Section: 4.2. Structure of an MPI program in C and the six essential
     routines
   Listing 4.1 (repository: introduction-parallel-computing) */

/* hello_mpi.c - First MPI program: each process identifies itself */
#include <stdio.h>
#include <mpi.h>

int main(int argc, char *argv[])
{
    int rank, size, len;
    char name[MPI_MAX_PROCESSOR_NAME];

    MPI_Init(&argc, &argv);                  /* 1. start the MPI environment */
    MPI_Comm_size(MPI_COMM_WORLD, &size);    /* 2. total number of processes */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);    /* 3. identifier (rank) */
    MPI_Get_processor_name(name, &len);

    printf("Hello from process %d of %d (host: %s)\n", rank, size, name);

    MPI_Finalize();                          /* 4. shut down MPI */
    return 0;
}
