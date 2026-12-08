/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 5. Shared-Memory Programming: OpenMP
   Section: 5.7.1. Computing π with the Monte Carlo method
   Listing 5.11 (repository: introduction-parallel-computing) */

/* pi_montecarlo.c - Estimating pi by Monte Carlo with OpenMP */
#include <stdio.h>
#include <omp.h>

/* xorshift64 generator: fast, reproducible and with private state per thread */
static double random01(unsigned long long *s)
{
    *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17;
    return (*s >> 11) * (1.0 / 9007199254740992.0);   /* [0, 1) */
}

int main(void)
{
    const long N = 100000000L;              /* number of points */
    long inside = 0;
    double t0 = omp_get_wtime();

    #pragma omp parallel reduction(+:inside)
    {
        /* a different seed for each thread */
        unsigned long long s = 88172645463325252ULL
                               + 7919ULL * omp_get_thread_num();
        #pragma omp for
        for (long i = 0; i < N; i++) {
            double x = random01(&s), y = random01(&s);
            if (x * x + y * y <= 1.0) inside++;
        }
    }
    double pi = 4.0 * inside / N;
    printf("pi ~ %.6f (error %.1e) with %d threads in %.3f s\n",
           pi, pi - 3.141592653589793, omp_get_max_threads(),
           omp_get_wtime() - t0);
    return 0;
}
