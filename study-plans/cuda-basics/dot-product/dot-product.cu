#include <cuda_runtime.h>

__global__ void dot_kernel(const float* A, const float* B, float* result, int N) {
    // Write code here
    __shared__ float smem[256];
    unsigned int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    float res = 0.0f;
    if (idx < N) {
        res = A[idx] * B[idx];
    }
    smem[tid] = res;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, smem[0]);
    }
    
    
}

extern "C" void solve(const float* A, const float* B, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(result, 0, sizeof(float));
    dot_kernel<<<blocks, threads>>>(A, B, result, N);
    cudaDeviceSynchronize();
}
