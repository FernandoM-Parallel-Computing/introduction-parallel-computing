/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 10. Annotated Solutions
   Section: CUDA challenges
   Listing 10.13 (repository: introduction-parallel-computing) */

/* r13_histogram_cuda.cu - Challenge R13: 256-bin histogram of a vector
   of bytes with atomics in global memory and in shared memory */
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do { cudaError_t e_ = (call);                        \
    if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error '%s' at %s:%d\n", \
        cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

#ifndef N
#define N (1 << 26)                     /* 64 MB of data */
#endif
#define BINS 256

__global__ void hist_global(const unsigned char *x, unsigned *h, int n)
{
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        atomicAdd(&h[x[i]], 1u);         /* all compete in global memory */
}

__global__ void hist_shared(const unsigned char *x, unsigned *h, int n)
{
    __shared__ unsigned hl[BINS];        /* local histogram of the block */
    for (int c = threadIdx.x; c < BINS; c += blockDim.x) hl[c] = 0;
    __syncthreads();
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        atomicAdd(&hl[x[i]], 1u);        /* atomics in shared memory */
    __syncthreads();
    for (int c = threadIdx.x; c < BINS; c += blockDim.x)
        atomicAdd(&h[c], hl[c]);         /* one addition per bin and block */
}

int main(void)
{
    unsigned char *x = (unsigned char *)malloc(N);
    unsigned ref[BINS] = {0}, h[BINS];
    unsigned s = 12345u;
    for (int i = 0; i < N; i++) {        /* data with a triangular shape */
        s = 1664525u * s + 1013904223u;
        unsigned a = s >> 24;
        s = 1664525u * s + 1013904223u;
        x[i] = (unsigned char)((a + (s >> 24)) / 2);
        ref[x[i]]++;
    }
    unsigned char *dx; unsigned *dh;
    CHECK(cudaMalloc(&dx, N));
    CHECK(cudaMalloc(&dh, BINS * sizeof(unsigned)));
    CHECK(cudaMemcpy(dx, x, N, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int v = 0; v < 2; v++) {
        CHECK(cudaMemset(dh, 0, BINS * sizeof(unsigned)));
        cudaEventRecord(e0);
        if (v == 0) hist_global<<<160, 256>>>(dx, dh, N);
        else        hist_shared<<<160, 256>>>(dx, dh, N);
        cudaEventRecord(e1);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(h, dh, sizeof(h), cudaMemcpyDeviceToHost));
        float ms;
        cudaEventElapsedTime(&ms, e0, e1);
        int ok = 1;
        for (int c = 0; c < BINS; c++) ok &= (h[c] == ref[c]);
        printf("%-10s %8.3f ms  %s  (bin 127: %u)\n",
               v ? "shared" : "global", ms,
               ok ? "correct" : "ERROR", h[127]);
    }
    cudaFree(dx); cudaFree(dh); free(x);
    return 0;
}
