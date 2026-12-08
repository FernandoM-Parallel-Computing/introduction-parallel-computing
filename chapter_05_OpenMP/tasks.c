/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 5. Shared-Memory Programming: OpenMP
   Section: 5.6. Task parallelism: task and taskwait
   Listing 5.10 (repository: introduction-parallel-computing) */

/* tasks.c - Divide-and-conquer sum with OpenMP tasks (OpenMP 3.0) */
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#define THRESHOLD 100000

double sum_rec(const double *v, long lo, long hi)
{
    if (hi - lo <= THRESHOLD) {                   /* sequential base case */
        double s = 0.0;
        for (long i = lo; i < hi; i++) s += v[i];
        return s;
    }
    long mid = lo + (hi - lo) / 2;
    double left, right;
    #pragma omp task shared(left)                 /* child task 1 */
    left = sum_rec(v, lo, mid);
    #pragma omp task shared(right)                /* child task 2 */
    right = sum_rec(v, mid, hi);
    #pragma omp taskwait                          /* wait for both */
    return left + right;
}

int main(void)
{
    long n = 50000000L;
    double *v = malloc(n * sizeof(double)), total;
    for (long i = 0; i < n; i++) v[i] = 0.5;

    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        #pragma omp single            /* one thread creates the root task */
        total = sum_rec(v, 0, n);
    }
    printf("Sum = %.1f (expected %.1f) in %.3f s with %d threads\n",
           total, 0.5 * n, omp_get_wtime() - t0, omp_get_max_threads());
    free(v);
    return 0;
}
