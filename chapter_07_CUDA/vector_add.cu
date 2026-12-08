/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 7. GPU Programming with CUDA
   Section: 7.4.1. Explicit memory: cudaMalloc and cudaMemcpy
   Listing 7.4 (repository: introduction-parallel-computing) */

/* vector_add.cu - Vector addition c = a + b on the GPU with the complete
   flow: allocate, copy, launch the kernel, copy back, free */
#include <cstdio>
#include <cstdlib>
#include <cmath>

#define CHECK(call) do { cudaError_t e_ = (call);                        \
    if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error '%s' at %s:%d\n", \
        cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

#ifndef N
#define N (1 << 24)                  /* 16,777,216 elements (64 MB) */
#endif

__global__ void add(const float *a, const float *b, float *c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;   /* global index */
    if (i < n)                    /* the last block may have spare threads */
        c[i] = a[i] + b[i];
}

int main(void)
{
    size_t bytes = N * sizeof(float);
    float *a = (float *)malloc(bytes), *b = (float *)malloc(bytes);
    float *c = (float *)malloc(bytes);
    for (int i = 0; i < N; i++) {
        a[i] = sinf(i) * sinf(i);
        b[i] = cosf(i) * cosf(i);
    }

    float *d_a, *d_b, *d_c;                       /* 1. allocate on the GPU */
    CHECK(cudaMalloc(&d_a, bytes));
    CHECK(cudaMalloc(&d_b, bytes));
    CHECK(cudaMalloc(&d_c, bytes));

    cudaEvent_t t0, t1, t2, t3;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventCreate(&t2); cudaEventCreate(&t3);

    cudaEventRecord(t0);                          /* 2. copy CPU -> GPU */
    CHECK(cudaMemcpy(d_a, a, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, b, bytes, cudaMemcpyHostToDevice));
    cudaEventRecord(t1);
    int threads = 256;                            /* 3. launch the kernel */
    int blocks = (N + threads - 1) / threads;
    add<<<blocks, threads>>>(d_a, d_b, d_c, N);
    CHECK(cudaGetLastError());
    cudaEventRecord(t2);                          /* 4. copy GPU -> CPU */
    CHECK(cudaMemcpy(c, d_c, bytes, cudaMemcpyDeviceToHost));
    cudaEventRecord(t3);
    cudaEventSynchronize(t3);

    double err = 0.0;                     /* sin^2 + cos^2 = 1 */
    for (int i = 0; i < N; i++) err = fmax(err, fabs(c[i] - 1.0));
    float ms_h2d, ms_ker, ms_d2h;
    cudaEventElapsedTime(&ms_h2d, t0, t1);
    cudaEventElapsedTime(&ms_ker, t1, t2);
    cudaEventElapsedTime(&ms_d2h, t2, t3);
    printf("%d blocks of %d threads, maximum error %.1e\n",
           blocks, threads, err);
    printf("Copy CPU->GPU: %7.2f ms\n", ms_h2d);
    printf("Kernel:        %7.2f ms\n", ms_ker);
    printf("Copy GPU->CPU: %7.2f ms\n", ms_d2h);

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);  /* 5. free */
    free(a); free(b); free(c);
    return 0;
}
