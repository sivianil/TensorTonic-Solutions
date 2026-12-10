#include <cuda_runtime.h>
#include<math.h>

__global__ void softmax_kernel(const float* input, float* output, int N) {
    // Write the float32 results into output; this kernel returns no value.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float denominator = 0.0f;
    float row_max = -INFINITY;
    // Find the maximum of the input vector by reducing the full vector into one
    for (int i = 0; i < N; i++) {
        row_max = fmaxf(row_max, input[i]);
    }
    // Compute the sum of the exponentials
    for (int i = 0; i < N; i++) {
        denominator += expf(input[i] - row_max);
    }

    if (idx < N) {
        output[idx] = expf(input[idx] - row_max) / denominator;
    }
    
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    softmax_kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}