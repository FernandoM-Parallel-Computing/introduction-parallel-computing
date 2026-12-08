/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 5. Shared-Memory Programming: OpenMP
   Section: 5.7.2. Matrix multiplication
   Listing 5.12 (repository: introduction-parallel-computing) */

/* matmul_omp.c - Matrix multiplication C = A * B with OpenMP */
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main(int argc, char *argv[])
{
    int n = (argc > 1) ? atoi(argv[1]) : 800;
    double *A = malloc((size_t)n * n * sizeof(double));
    double *B = malloc((size_t)n * n * sizeof(double));
    double *C = malloc((size_t)n * n * sizeof(double));
    for (long i = 0; i < (long)n * n; i++) { A[i] = 1.0; B[i] = 2.0; }

    for (int h = 1; h <= omp_get_num_procs(); h *= 2) {
        double t0 = omp_get_wtime();
        #pragma omp parallel for num_threads(h)
        for (int i = 0; i < n; i++) {        /* each thread: a block of rows */
            for (int j = 0; j < n; j++) C[i * n + j] = 0.0;
            for (int k = 0; k < n; k++) {    /* i-k-j order: good locality */
                double a = A[i * n + k];
                for (int j = 0; j < n; j++) C[i * n + j] += a * B[k * n + j];
            }
        }
        double t = omp_get_wtime() - t0;
        printf("n = %d, %2d threads: %.3f s, %.2f GFLOPS, C[0] = %.0f\n",
               n, h, t, 2.0 * n * n * n / t * 1e-9, C[0]);
    }
    free(A); free(B); free(C);
    return 0;
}
