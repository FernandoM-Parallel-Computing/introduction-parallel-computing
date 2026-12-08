/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 8. Parallel Computing Labs
   Section: 8.3.1. Lab 6: Parallel regions, variable scope and race
     conditions
   Listing 8.6 (repository: introduction-parallel-computing) */

/* p6_statistics.c - Lab 6: statistics of a vector with OpenMP.
   Sum and mean (reduction), maximum (critical) and histogram (atomic). */
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#define N 20000000
#define BINS 10

int main(void)
{
    float *marks = malloc(N * sizeof(float));
    unsigned s = 12345u;
    for (int i = 0; i < N; i++) {                  /* marks between 0 and 10 */
        s = 1664525u * s + 1013904223u;
        marks[i] = (s >> 8) % 1001 / 100.0f;
    }
    double sum = 0.0;
    float maximum = 0.0f;
    long hist[BINS] = {0};
    double t0 = omp_get_wtime();

    #pragma omp parallel
    {
        float max_local = 0.0f;                     /* private to each thread */
        #pragma omp for reduction(+:sum)
        for (int i = 0; i < N; i++) {
            sum += marks[i];
            if (marks[i] > max_local) max_local = marks[i];
            int c = (int)marks[i];
            if (c == BINS) c = BINS - 1;            /* a 10 goes to [9,10] */
            #pragma omp atomic
            hist[c]++;
        }
        #pragma omp critical                        /* one access per thread */
        if (max_local > maximum) maximum = max_local;
    }
    double t = omp_get_wtime() - t0;
    printf("%d threads, %.3f s: mean = %.3f, maximum = %.2f\n",
           omp_get_max_threads(), t, sum / N, maximum);
    for (int c = 0; c < BINS; c++)
        printf("[%d,%d)%s %ld\n", c, c + 1,
               c == BINS - 1 ? "]" : " ", hist[c]);
    free(marks);
    return 0;
}
