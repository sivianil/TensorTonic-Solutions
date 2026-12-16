#include <cuda_runtime.h>

__global__ void dropout_kernel(const float* input, const float* mask, float* output, float p, int N) {
    int tid = threadIdx.x;
    int id = blockIdx.x * blockDim.x + tid;

    if (id < N) {
        output[id] = (input[id] * mask[id]) / (1 - p);
    }
    
}

extern "C" void solve(const float* input, const float* mask, float* output, float p, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    dropout_kernel<<<blocks, threads>>>(input, mask, output, p, N);
    cudaDeviceSynchronize();
}