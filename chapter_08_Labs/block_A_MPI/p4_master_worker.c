/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 8. Parallel Computing Labs
   Section: 8.2.4. Lab 4: Master-worker scheme with dynamic distribution
   Listing 8.4 (repository: introduction-parallel-computing) */

/* p4_master_worker.c - Lab 4: dynamic work pool.
   The master hands out intervals and the workers count primes. */
#include <stdio.h>
#include <mpi.h>
#define LIMIT    3000000L          /* count the primes smaller than LIMIT */
#define CHUNK    50000L            /* size of each task */
#define TAG_TASK 1
#define TAG_END  2

static int is_prime(long n)
{
    if (n < 2) return 0;
    if (n % 2 == 0) return n == 2;
    for (long d = 3; d * d <= n; d += 2) if (n % d == 0) return 0;
    return 1;
}

int main(int argc, char *argv[])
{
    int rank, p;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    double t0 = MPI_Wtime();
    if (rank == 0) {                                     /* ---- master ---- */
        long next = 0, total = 0, count;
        int active = 0, tasks[64] = {0};
        MPI_Status st;
        for (int w = 1; w < p; w++) {           /* one task for each worker */
            MPI_Send(&next, 1, MPI_LONG, w, TAG_TASK, MPI_COMM_WORLD);
            next += CHUNK;  active++;
        }
        while (active > 0) {
            MPI_Recv(&count, 1, MPI_LONG, MPI_ANY_SOURCE, MPI_ANY_TAG,
                     MPI_COMM_WORLD, &st);
            total += count;  tasks[st.MPI_SOURCE]++;
            if (next < LIMIT) {                          /* more work */
                MPI_Send(&next, 1, MPI_LONG, st.MPI_SOURCE, TAG_TASK,
                         MPI_COMM_WORLD);
                next += CHUNK;
            } else {                                     /* order to finish */
                MPI_Send(&next, 1, MPI_LONG, st.MPI_SOURCE, TAG_END,
                         MPI_COMM_WORLD);
                active--;
            }
        }
        printf("Primes < %ld: %ld in %.3f s\n", LIMIT, total,
               MPI_Wtime() - t0);
        for (int w = 1; w < p; w++)
            printf("  worker %d: %d tasks\n", w, tasks[w]);
    } else {                                             /* ---- worker ---- */
        long start;
        MPI_Status st;
        for (;;) {
            MPI_Recv(&start, 1, MPI_LONG, 0, MPI_ANY_TAG, MPI_COMM_WORLD, &st);
            if (st.MPI_TAG == TAG_END) break;
            long count = 0;
            long end = (start + CHUNK < LIMIT) ? start + CHUNK : LIMIT;
            for (long n = start; n < end; n++) count += is_prime(n);
            MPI_Send(&count, 1, MPI_LONG, 0, TAG_TASK, MPI_COMM_WORLD);
        }
    }
    MPI_Finalize();
    return 0;
}
