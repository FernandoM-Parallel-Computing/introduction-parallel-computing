/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 10. Annotated Solutions
   Section: OpenMP challenges
   Listing 10.8 (repository: introduction-parallel-computing) */

/* r8_max_omp.c - Challenge 8: maximum value of a vector and its position.
   Each thread looks for its local maximum; they are combined in a critical
   section. (Compatible with OpenMP 2.0, which lacks reduction(max:...)). */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

int main(void)
{
    const long n = 40000000L;
    double *v = malloc(n * sizeof(double)), max_glob = -INFINITY;
    long pos_glob = -1;
    for (long i = 0; i < n; i++) v[i] = sin(0.000001 * i) * cos(0.0003 * i);
    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        double max_loc = -INFINITY;
        long pos_loc = -1;
        #pragma omp for nowait
        for (long i = 0; i < n; i++)
            if (v[i] > max_loc) { max_loc = v[i]; pos_loc = i; }
        #pragma omp critical
        {   /* in case of a tie, the lowest position is kept */
            if (max_loc > max_glob ||
                (max_loc == max_glob && pos_loc < pos_glob)) {
                max_glob = max_loc;
                pos_glob = pos_loc;
            }
        }
    }
    printf("max = %.10f at position %ld (%d threads, %.3f s)\n", max_glob,
           pos_glob, omp_get_max_threads(), omp_get_wtime() - t0);
    free(v);
    return 0;
}
