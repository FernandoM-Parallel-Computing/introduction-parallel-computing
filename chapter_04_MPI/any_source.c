/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 4. Message-Passing Programming: MPI
   Section: 4.3.3. The MPI_Status structure
   Listing 4.7 (repository: introduction-parallel-computing) */

/* any_source.c - Process 0 receives results in order of arrival */
#include <stdio.h>
#include <mpi.h>

int main(int argc, char *argv[])
{
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (rank != 0) {
        long result = 0;                  /* work of variable cost */
        for (long i = 1; i <= 2000000L * rank; i++) result += i % 7;
        MPI_Send(&result, 1, MPI_LONG, 0, rank, MPI_COMM_WORLD);
    } else {
        for (int k = 1; k < size; k++) {
            long r;
            MPI_Status st;
            MPI_Recv(&r, 1, MPI_LONG, MPI_ANY_SOURCE, MPI_ANY_TAG,
                     MPI_COMM_WORLD, &st);
            printf("Received from P%d (tag %d): %ld\n",
                   st.MPI_SOURCE, st.MPI_TAG, r);
        }
    }
    MPI_Finalize();
    return 0;
}
