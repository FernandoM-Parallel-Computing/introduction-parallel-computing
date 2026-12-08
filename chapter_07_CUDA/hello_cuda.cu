/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 7. GPU Programming with CUDA
   Section: 7.3.3. The first program: hello from the GPU
   Listing 7.1 (repository: introduction-parallel-computing) */

/* hello_cuda.cu - First CUDA program: each GPU thread introduces itself.
   Compile in Colab:  !nvcc -arch=sm_75 hello_cuda.cu -o hello_cuda   */
#include <cstdio>

__global__ void hello(void)                 /* kernel: runs on the GPU */
{
    int global = blockIdx.x * blockDim.x + threadIdx.x;
    printf("Hello from thread %d of block %d (global thread %d)\n",
           threadIdx.x, blockIdx.x, global);
}

int main(void)
{
    printf("Hello from the CPU (host)\n");
    hello<<<2, 4>>>();             /* grid of 2 blocks of 4 threads */
    cudaError_t err = cudaGetLastError();      /* launch error */
    if (err == cudaSuccess)
        err = cudaDeviceSynchronize();        /* wait for the GPU */
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    printf("The GPU has finished\n");
    return 0;
}
