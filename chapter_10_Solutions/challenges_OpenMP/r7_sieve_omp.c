/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 10. Annotated Solutions
   Section: OpenMP challenges
   Listing 10.7 (repository: introduction-parallel-computing) */

/* r7_sieve_omp.c - Challenge 7: segmented sieve of Eratosthenes in parallel.
   The primes up to sqrt(N) are computed first; each thread sieves segments. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#define SEG 32768                                   /* segment size */

int main(void)
{
    const long N = 100000000L;
    long root = (long)sqrt((double)N), np = 0, total = 0;
    char *small = calloc(root + 1, 1);              /* small sieve */
    long *primes = malloc((root + 1) * sizeof(long));
    for (long i = 2; i <= root; i++)
        if (!small[i]) {
            primes[np++] = i;
            for (long j = i * i; j <= root; j += i) small[j] = 1;
        }
    double t0 = omp_get_wtime();
    #pragma omp parallel reduction(+:total)
    {
        char marks[SEG];                            /* private to each thread */
        #pragma omp for schedule(dynamic)
        for (long lo = 0; lo <= N; lo += SEG) {
            long hi = (lo + SEG - 1 < N) ? lo + SEG - 1 : N;
            memset(marks, 0, SEG);
            for (long k = 0; k < np; k++) {
                long pr = primes[k], m = (lo + pr - 1) / pr * pr;
                if (m < pr * pr) m = pr * pr;
                for (long j = m; j <= hi; j += pr) marks[j - lo] = 1;
            }
            for (long x = (lo < 2 ? 2 : lo); x <= hi; x++)
                total += !marks[x - lo];
        }
    }
    printf("Primes <= %ld: %ld (%d threads, %.3f s)\n", N, total,
           omp_get_max_threads(), omp_get_wtime() - t0);
    free(small); free(primes);
    return 0;
}
