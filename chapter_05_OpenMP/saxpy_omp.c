/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 5. Shared-Memory Programming: OpenMP
   Section: 5.3.1. The for construct
   Listing 5.5 (repository: introduction-parallel-computing) */

/* saxpy_omp.c - y = a*x + y in parallel and measurement of the speedup */
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#define N 20000000

int main(void)
{
    float *x = malloc(N * sizeof(float)), *y = malloc(N * sizeof(float));
    const float a = 2.5f;
    for (int i = 0; i < N; i++) { x[i] = 1.0f; y[i] = 2.0f; }

    for (int h = 1; h <= omp_get_num_procs(); h *= 2) {
        omp_set_num_threads(h);
        for (int i = 0; i < N; i++) y[i] = 2.0f;      /* reset y */
        double t0 = omp_get_wtime();
        for (int rep = 0; rep < 10; rep++) {
            #pragma omp parallel for
            for (int i = 0; i < N; i++)
                y[i] = a * x[i] + y[i];
        }
        double t = omp_get_wtime() - t0;
        printf("%2d threads: %.3f s\n", h, t);
    }
    printf("y[0] = %.1f (expected 27.0 = 2 + 10 * 2.5 * 1)\n", y[0]);
    free(x); free(y);
    return 0;
}
