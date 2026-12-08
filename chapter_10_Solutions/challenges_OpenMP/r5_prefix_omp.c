/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 10. Annotated Solutions
   Section: OpenMP challenges
   Listing 10.5 (repository: introduction-parallel-computing) */

/* r5_prefix_omp.c - Challenge 5: two-pass parallel prefix sum.
   1) each thread accumulates its block; 2) the offsets are computed;
   3) each thread adds its offset to its block. */
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main(void)
{
    const long n = 50000000L;
    long *v = malloc(n * sizeof(long)), *offs = NULL;
    for (long i = 0; i < n; i++) v[i] = 1;      /* expected prefix: i+1 */
    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        int id = omp_get_thread_num(), nt = omp_get_num_threads();
        #pragma omp single
        offs = calloc(nt + 1, sizeof(long));
        long lo = n * id / nt, hi = n * (id + 1) / nt;    /* thread's block */
        for (long i = lo + 1; i < hi; i++) v[i] += v[i - 1];   /* pass 1 */
        offs[id + 1] = (hi > lo) ? v[hi - 1] : 0;
        #pragma omp barrier
        #pragma omp single                         /* prefix of the totals */
        for (int h = 1; h <= nt; h++) offs[h] += offs[h - 1];
        for (long i = lo; i < hi; i++) v[i] += offs[id];      /* pass 2 */
    }
    double t = omp_get_wtime() - t0;
    int ok = 1;
    for (long i = 0; i < n; i++) if (v[i] != i + 1) { ok = 0; break; }
    printf("%d threads: %.3f s, %s (v[n-1] = %ld)\n", omp_get_max_threads(), t,
           ok ? "correct" : "ERROR", v[n - 1]);
    free(v); free(offs);
    return 0;
}
