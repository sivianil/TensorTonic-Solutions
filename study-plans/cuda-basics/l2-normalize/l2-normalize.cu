#include <cuda_runtime.h>
#include <math.h>

__global__ void reduce_sq_sum(const float* input, float* result, int N) {
    // Write code here
    __shared__ float smem[256];
    unsigned int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    float res = 0.0f;
    if (idx < N) {
        res = fabsf(input[idx]);
    }
    smem[tid] = res * res;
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

__global__ void divide_by_sqrt(const float* input, float* output, const float* result, int N) {
    // Write code here
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        output[idx] = input[idx] / sqrtf(*result);
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    float* d_sum;
    cudaMalloc(&d_sum, sizeof(float));
    cudaMemset(d_sum, 0, sizeof(float));

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    reduce_sq_sum<<<blocks, threads>>>(input, d_sum, N);
    divide_by_sqrt<<<blocks, threads>>>(input, output, d_sum, N);

    cudaDeviceSynchronize();
    cudaFree(d_sum);
}
