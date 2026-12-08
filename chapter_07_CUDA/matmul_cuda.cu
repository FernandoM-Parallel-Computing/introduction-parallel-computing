/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 7. GPU Programming with CUDA
   Section: 7.6.2. Naive and tiled matrix multiplication
   Listing 7.7 (repository: introduction-parallel-computing) */

/* matmul_cuda.cu - Matrix product C = A*B on the GPU: naive version
   and tiled version with shared memory */
#include <cstdio>
#include <cstdlib>
#include <cmath>

#define CHECK(call) do { cudaError_t e_ = (call);                        \
    if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error '%s' at %s:%d\n", \
        cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

#ifndef N
#define N 1024                 /* N x N matrices, N a multiple of TILE */
#endif
#define TILE 16                /* blocks of 16 x 16 = 256 threads */

__global__ void matmul_naive(const float *A, const float *B, float *C, int n)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; k++)          /* everything from global memory */
            sum += A[row * n + k] * B[k * n + col];
        C[row * n + col] = sum;
    }
}

__global__ void matmul_tiles(const float *A, const float *B, float *C, int n)
{
    __shared__ float As[TILE][TILE], Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty, col = blockIdx.x * TILE + tx;
    float sum = 0.0f;
    for (int t = 0; t < n / TILE; t++) {     /* walk over the tiles along k */
        As[ty][tx] = A[row * n + t * TILE + tx];      /* cooperative load */
        Bs[ty][tx] = B[(t * TILE + ty) * n + col];
        __syncthreads();                     /* tiles complete */
        for (int k = 0; k < TILE; k++)       /* reuse shared memory */
            sum += As[ty][k] * Bs[k][tx];
        __syncthreads();                     /* before overwriting them */
    }
    C[row * n + col] = sum;
}

int main(void)
{
    size_t bytes = (size_t)N * N * sizeof(float);
    float *A = (float *)malloc(bytes), *B = (float *)malloc(bytes);
    float *C1 = (float *)malloc(bytes), *C2 = (float *)malloc(bytes);
    for (int i = 0; i < N * N; i++) {
        A[i] = (float)(i % 7) - 3.0f;
        B[i] = (float)(i % 5) - 2.0f;
    }
    float *dA, *dB, *dC;
    CHECK(cudaMalloc(&dA, bytes)); CHECK(cudaMalloc(&dB, bytes));
    CHECK(cudaMalloc(&dC, bytes));
    CHECK(cudaMemcpy(dA, A, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, B, bytes, cudaMemcpyHostToDevice));

    dim3 threads(TILE, TILE), blocks(N / TILE, N / TILE);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    float ms1, ms2;
    double gflop = 2.0 * N * N * (double)N / 1e9;

    cudaEventRecord(e0);
    matmul_naive<<<blocks, threads>>>(dA, dB, dC, N);
    cudaEventRecord(e1);
    CHECK(cudaGetLastError()); CHECK(cudaEventSynchronize(e1));
    cudaEventElapsedTime(&ms1, e0, e1);
    CHECK(cudaMemcpy(C1, dC, bytes, cudaMemcpyDeviceToHost));

    cudaEventRecord(e0);
    matmul_tiles<<<blocks, threads>>>(dA, dB, dC, N);
    cudaEventRecord(e1);
    CHECK(cudaGetLastError()); CHECK(cudaEventSynchronize(e1));
    cudaEventElapsedTime(&ms2, e0, e1);
    CHECK(cudaMemcpy(C2, dC, bytes, cudaMemcpyDeviceToHost));

    double err = 0.0;               /* check one row on the CPU */
    for (int j = 0; j < N; j++) {
        double ref = 0.0;
        for (int k = 0; k < N; k++) ref += (double)A[k] * B[k * N + j];
        err = fmax(err, fmax(fabs(C1[j] - ref), fabs(C2[j] - ref)));
    }
    double diff = 0.0;              /* both versions must agree */
    for (int i = 0; i < N * N; i++) diff = fmax(diff, fabs(C1[i] - C2[i]));
    printf("N = %d, error in row 0: %.1e, naive-tiles difference: %.1e\n",
           N, err, diff);
    printf("Naive:   %8.2f ms  %7.1f GFLOP/s\n", ms1, gflop / (ms1 / 1e3));
    printf("Tiles:   %8.2f ms  %7.1f GFLOP/s\n", ms2, gflop / (ms2 / 1e3));
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    free(A); free(B); free(C1); free(C2);
    return 0;
}
