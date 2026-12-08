/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 8. Parallel Computing Labs
   Section: 8.3.3. Lab 8: Matrix multiplication, cache locality and
     scaling
   Listing 8.8 (repository: introduction-parallel-computing) */

/* p8_matmul_order.c - Lab 8: effect of the loop order (i-j-k versus
   i-k-j) and of the number of threads on the matrix product */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static void ijk(int n, const double *A, const double *B, double *C)
{
    #pragma omp parallel for
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int k = 0; k < n; k++) s += A[i * n + k] * B[k * n + j];
            C[i * n + j] = s;           /* B is traversed by columns */
        }
}

static void ikj(int n, const double *A, const double *B, double *C)
{
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        memset(&C[i * n], 0, n * sizeof(double));
        for (int k = 0; k < n; k++) {
            double a = A[i * n + k];
            for (int j = 0; j < n; j++) C[i * n + j] += a * B[k * n + j];
        }
    }
}

int main(int argc, char *argv[])
{
    int n = (argc > 1) ? atoi(argv[1]) : 1000;
    double *A = malloc((size_t)n * n * 8), *B = malloc((size_t)n * n * 8);
    double *C = malloc((size_t)n * n * 8);
    for (long k = 0; k < (long)n * n; k++) { A[k] = 1.0; B[k] = 2.0; }
    printf("n = %d\n%7s %12s %12s\n", n, "threads", "i-j-k (s)", "i-k-j (s)");
    for (int h = 1; h <= omp_get_num_procs(); h *= 2) {
        omp_set_num_threads(h);
        double t0 = omp_get_wtime();  ijk(n, A, B, C);
        double t1 = omp_get_wtime();  ikj(n, A, B, C);
        double t2 = omp_get_wtime();
        printf("%7d %12.3f %12.3f   (C[0] = %.0f)\n",
               h, t1 - t0, t2 - t1, C[0]);
    }
    free(A); free(B); free(C);
    return 0;
}
