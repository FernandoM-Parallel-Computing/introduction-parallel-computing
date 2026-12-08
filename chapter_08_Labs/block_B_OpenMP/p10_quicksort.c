/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 8. Parallel Computing Labs
   Section: 8.3.5. Lab 10: Recursive parallelism with tasks: quicksort
   Listing 8.10 (repository: introduction-parallel-computing) */

/* p10_quicksort.c - Lab 10: parallel quicksort with OpenMP tasks */
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#define THRESHOLD 10000       /* below this: sequential sorting */

static void swap(int *a, int *b) { int t = *a; *a = *b; *b = t; }

static int partition(int *v, int lo, int hi)      /* pivot: middle element */
{
    int pivot = v[lo + (hi - lo) / 2], i = lo - 1, j = hi + 1;
    for (;;) {
        do i++; while (v[i] < pivot);
        do j--; while (v[j] > pivot);
        if (i >= j) return j;
        swap(&v[i], &v[j]);
    }
}

static void quicksort(int *v, int lo, int hi)
{
    if (lo >= hi) return;
    int m = partition(v, lo, hi);
    if (hi - lo < THRESHOLD) {           /* coarse grain: sequential */
        quicksort(v, lo, m);
        quicksort(v, m + 1, hi);
    } else {
        #pragma omp task                 /* v: firstprivate (pointer) */
        quicksort(v, lo, m);
        #pragma omp task
        quicksort(v, m + 1, hi);
        #pragma omp taskwait
    }
}

int main(int argc, char *argv[])
{
    int n = (argc > 1) ? atoi(argv[1]) : 20000000;
    int *v = malloc(n * sizeof(int));
    unsigned s = 2026u;
    for (int i = 0; i < n; i++) {        /* pseudo-random data */
        s = 1664525u * s + 1013904223u;
        v[i] = s >> 1;
    }
    double t0 = omp_get_wtime();
    #pragma omp parallel
    #pragma omp single
    quicksort(v, 0, n - 1);
    double t = omp_get_wtime() - t0;
    int ok = 1;
    for (int i = 1; i < n; i++) if (v[i - 1] > v[i]) { ok = 0; break; }
    printf("n = %d, %d threads: %.3f s, %s\n", n, omp_get_max_threads(), t,
           ok ? "sorted correctly" : "ERROR");
    free(v);
    return 0;
}
