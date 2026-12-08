/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 5. Shared-Memory Programming: OpenMP
   Section: 5.2.2. Race conditions
   Listing 5.4 (repository: introduction-parallel-computing) */

/* race.c - Race condition in a shared histogram */
#include <stdio.h>
#include <omp.h>
#define N 10000000

int main(void)
{
    long hist_bad[4] = {0}, hist_good[4] = {0}, sum = 0;

    /* WRONG: several threads increment the same bins at the same time */
    #pragma omp parallel for
    for (int i = 0; i < N; i++)
        hist_bad[i % 4]++;

    /* RIGHT: each increment is performed atomically */
    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        #pragma omp atomic
        hist_good[i % 4]++;
    }

    /* RIGHT AND EFFICIENT for a scalar: private copies + combination */
    #pragma omp parallel for reduction(+:sum)
    for (int i = 0; i < N; i++)
        sum += i % 4;

    printf("Expected in each bin: %d\n", N / 4);
    printf("Unprotected: %ld %ld %ld %ld\n",
           hist_bad[0], hist_bad[1], hist_bad[2], hist_bad[3]);
    printf("With atomic: %ld %ld %ld %ld\n",
           hist_good[0], hist_good[1], hist_good[2], hist_good[3]);
    printf("Sum with reduction: %ld (expected %ld)\n", sum, 6L * (N / 4));
    return 0;
}
