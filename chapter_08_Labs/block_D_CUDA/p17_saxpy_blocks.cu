/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 8. Parallel Computing Labs
   Section: 8.5.2. Lab 17: SAXPY, effective bandwidth and block size
   Listing 8.17 (repository: introduction-parallel-computing) */

/* p17_saxpy_blocks.cu - Lab 17: SAXPY, effective bandwidth and
   the effect of the block size */
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do { cudaError_t e_ = (call);                        \
    if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error '%s' at %s:%d\n", \
        cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

#ifndef N
#define N (1 << 25)                 /* 33.5 million elements */
#endif
#define REPS 20

__global__ void saxpy(int n, float a, const float *x, float *y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

int main(void)
{
    cudaDeviceProp p;
    int clock_khz, bus_bits;          /* CUDA 13: queried as attributes */
    CHECK(cudaGetDeviceProperties(&p, 0));
    CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, 0));
    CHECK(cudaDeviceGetAttribute(&bus_bits,
                                 cudaDevAttrGlobalMemoryBusWidth, 0));
    /* theoretical peak: 2 transfers per cycle (DDR) x bus width */
    double peak = 2.0 * clock_khz * 1e3 * (bus_bits / 8) / 1e9;
    printf("%s: theoretical bandwidth %.0f GB/s\n", p.name, peak);

    size_t bytes = (size_t)N * sizeof(float);
    float *x = (float *)malloc(bytes), *y = (float *)malloc(bytes);
    for (int i = 0; i < N; i++) { x[i] = 1.0f; y[i] = 0.0f; }
    float *dx, *dy;
    CHECK(cudaMalloc(&dx, bytes)); CHECK(cudaMalloc(&dy, bytes));
    CHECK(cudaMemcpy(dx, x, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dy, y, bytes, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);

    printf("%8s %9s %10s %10s\n", "threads", "blocks", "t (ms)", "GB/s");
    for (int threads = 32; threads <= 1024; threads *= 2) {
        int blocks = (N + threads - 1) / threads;
        saxpy<<<blocks, threads>>>(N, 1.0f, dx, dy);     /* warm-up */
        cudaEventRecord(e0);
        for (int r = 0; r < REPS; r++)
            saxpy<<<blocks, threads>>>(N, 1.0f, dx, dy);
        cudaEventRecord(e1);
        CHECK(cudaGetLastError()); CHECK(cudaEventSynchronize(e1));
        float ms;
        cudaEventElapsedTime(&ms, e0, e1);
        ms /= REPS;
        /* SAXPY reads x and y and writes y: 3 accesses of 4 bytes each */
        printf("%8d %9d %10.3f %10.1f\n", threads, blocks, ms,
               3.0 * bytes / (ms * 1e6));
    }
    /* check: y = number of calls (6 sizes x (REPS + 1)) */
    CHECK(cudaMemcpy(y, dy, bytes, cudaMemcpyDeviceToHost));
    printf("y[0] = %.0f (expected %d)\n", y[0], 6 * (REPS + 1));
    cudaFree(dx); cudaFree(dy); free(x); free(y);
    return 0;
}
