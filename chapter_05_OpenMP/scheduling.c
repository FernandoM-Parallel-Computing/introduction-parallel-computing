/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 5. Shared-Memory Programming: OpenMP
   Section: 5.4.1. The schedule clause
   Listing 5.7 (repository: introduction-parallel-computing) */

/* scheduling.c - schedule with iterations of unequal cost */
#include <stdio.h>
#include <math.h>
#include <omp.h>
#define N 20000

/* The cost of iteration i grows with i (like a triangular matrix) */
static double work(int i)
{
    double s = 0.0;
    for (int k = 0; k < i; k++) s += sin(k * 1e-3);
    return s;
}

int main(void)
{
    double total, t0;
    total = 0.0; t0 = omp_get_wtime();
    #pragma omp parallel for schedule(static) reduction(+:total)
    for (int i = 0; i < N; i++) total += work(i);
    printf("static      : %.3f s\n", omp_get_wtime() - t0);

    total = 0.0; t0 = omp_get_wtime();
    #pragma omp parallel for schedule(static, 1) reduction(+:total)
    for (int i = 0; i < N; i++) total += work(i);
    printf("static, 1   : %.3f s\n", omp_get_wtime() - t0);

    total = 0.0; t0 = omp_get_wtime();
    #pragma omp parallel for schedule(dynamic, 16) reduction(+:total)
    for (int i = 0; i < N; i++) total += work(i);
    printf("dynamic, 16 : %.3f s\n", omp_get_wtime() - t0);

    total = 0.0; t0 = omp_get_wtime();
    #pragma omp parallel for schedule(guided) reduction(+:total)
    for (int i = 0; i < N; i++) total += work(i);
    printf("guided      : %.3f s   (total = %.3f)\n",
           omp_get_wtime() - t0, total);
    return 0;
}
