/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 8. Parallel Computing Labs
   Section: 8.5.1. Lab 16: First kernel and the cost of copies
   Listing 8.16 (repository: introduction-parallel-computing) */

/* p16_copies.cu - Lab 16: first kernel and the cost of the copies between
   the CPU and the GPU for increasing vector sizes */
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do { cudaError_t e_ = (call);                        \
    if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error '%s' at %s:%d\n", \
        cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

#ifndef NMAX
#define NMAX (1 << 26)              /* 67 million floats (256 MB) */
#endif

__global__ void add(const float *a, const float *b, float *c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main(void)
{
    size_t maxb = (size_t)NMAX * sizeof(float);
    float *a = (float *)malloc(maxb), *b = (float *)malloc(maxb);
    float *c = (float *)malloc(maxb);
    for (int i = 0; i < NMAX; i++) { a[i] = 1.0f; b[i] = 2.0f; }
    float *da, *db, *dc;
    CHECK(cudaMalloc(&da, maxb)); CHECK(cudaMalloc(&db, maxb));
    CHECK(cudaMalloc(&dc, maxb));
    cudaEvent_t e[4];
    for (int k = 0; k < 4; k++) cudaEventCreate(&e[k]);
    add<<<1, 32>>>(da, db, dc, 32);        /* GPU warm-up */
    CHECK(cudaDeviceSynchronize());

    printf("%10s %8s %9s %9s %9s %8s %9s\n", "n", "MB", "h2d(ms)",
           "kernel", "d2h(ms)", "%copies", "PCIe GB/s");
    for (int n = 1 << 16; n <= NMAX; n *= 4) {
        size_t bytes = (size_t)n * sizeof(float);
        cudaEventRecord(e[0]);
        CHECK(cudaMemcpy(da, a, bytes, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(db, b, bytes, cudaMemcpyHostToDevice));
        cudaEventRecord(e[1]);
        add<<<(n + 255) / 256, 256>>>(da, db, dc, n);
        CHECK(cudaGetLastError());
        cudaEventRecord(e[2]);
        CHECK(cudaMemcpy(c, dc, bytes, cudaMemcpyDeviceToHost));
        cudaEventRecord(e[3]);
        cudaEventSynchronize(e[3]);
        float h2d, ker, d2h;
        cudaEventElapsedTime(&h2d, e[0], e[1]);
        cudaEventElapsedTime(&ker, e[1], e[2]);
        cudaEventElapsedTime(&d2h, e[2], e[3]);
        for (int i = 0; i < n; i++)
            if (c[i] != 3.0f) { printf("Error in c[%d]\n", i); return 1; }
        float total = h2d + ker + d2h;
        printf("%10d %8.1f %9.3f %9.3f %9.3f %7.1f%% %9.2f\n", n,
               3.0 * bytes / 1e6, h2d, ker, d2h,
               100.0f * (h2d + d2h) / total,
               3.0 * bytes / ((h2d + d2h) * 1e6));
    }
    cudaFree(da); cudaFree(db); cudaFree(dc); free(a); free(b); free(c);
    return 0;
}
