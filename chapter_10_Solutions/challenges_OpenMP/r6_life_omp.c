/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 10. Annotated Solutions
   Section: OpenMP challenges
   Listing 10.6 (repository: introduction-parallel-computing) */

/* r6_life_omp.c - Challenge 6: Conway's Game of Life with OpenMP.
   Two grids (current and next) avoid race conditions. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#define N 1000
#define GENERATIONS 200

static unsigned char a[N + 2][N + 2], b[N + 2][N + 2];  /* border of zeros */

int main(void)
{
    unsigned s = 7u;
    for (int i = 1; i <= N; i++)
        for (int j = 1; j <= N; j++) {          /* 25 % live cells */
            s = 1664525u * s + 1013904223u;
            a[i][j] = (s >> 28) < 4;
        }
    double t0 = omp_get_wtime();
    for (int g = 0; g < GENERATIONS; g++) {
        #pragma omp parallel for schedule(static)
        for (int i = 1; i <= N; i++)
            for (int j = 1; j <= N; j++) {
                int neigh = a[i-1][j-1] + a[i-1][j] + a[i-1][j+1] + a[i][j-1]
                          + a[i][j+1] + a[i+1][j-1] + a[i+1][j] + a[i+1][j+1];
                b[i][j] = (neigh == 3) || (a[i][j] && neigh == 2);
            }
        memcpy(a, b, sizeof(a));                /* new grid becomes current */
    }
    long alive = 0;
    #pragma omp parallel for reduction(+:alive)
    for (int i = 1; i <= N; i++)
        for (int j = 1; j <= N; j++) alive += a[i][j];
    printf("%d threads: %d generations in %.3f s, %ld live cells\n",
           omp_get_max_threads(), GENERATIONS, omp_get_wtime() - t0, alive);
    return 0;
}
