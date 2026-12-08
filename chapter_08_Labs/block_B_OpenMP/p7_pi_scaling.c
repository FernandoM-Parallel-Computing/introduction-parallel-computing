/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 8. Parallel Computing Labs
   Section: 8.3.2. Lab 7: Numerical integration and the speedup curve
   Listing 8.7 (repository: introduction-parallel-computing) */

/* p7_pi_scaling.c - Lab 7: integration of pi and table of speedup
   and efficiency for 1, 2, 4, ... threads */
#include <stdio.h>
#include <omp.h>

static double compute_pi(long n)
{
    double h = 1.0 / n, sum = 0.0;
    #pragma omp parallel for reduction(+:sum)
    for (long i = 0; i < n; i++) {
        double x = h * (i + 0.5);
        sum += 4.0 / (1.0 + x * x);
    }
    return sum * h;
}

int main(void)
{
    const long n = 400000000L;
    double t1 = 0.0;
    printf("%7s %10s %10s %10s %16s\n",
           "threads", "time(s)", "S_p", "E_p", "pi");
    for (int h = 1; h <= 2 * omp_get_num_procs(); h *= 2) {
        omp_set_num_threads(h);
        double t0 = omp_get_wtime();
        double pi = compute_pi(n);
        double t = omp_get_wtime() - t0;
        if (h == 1) t1 = t;
        printf("%7d %10.3f %10.2f %10.2f %16.12f\n",
               h, t, t1 / t, t1 / t / h, pi);
    }
    return 0;
}
