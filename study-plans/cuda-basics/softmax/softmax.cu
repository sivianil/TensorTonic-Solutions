#include <cuda_runtime.h>
#include<math.h>

__global__ void softmax_kernel(const float* input, float* output, int N) {

    __shared__ float smem[256];

    int bid = blockIdx.x;
    int tid = threadIdx.x;

    // Add offset pointers of the current block to the base ptr 
    const float *in_block = input;
    float *out_block = output;
    float local_norm = 0.0f;
    float local_max = -INFINITY;

    // Compute local max and local sum for each thread
    for (int i = tid; i < N; i += blockDim.x) {
        float curr = in_block[i];
        if (curr > local_max) {
            // Update global max by using the correction term. Multiply norm with (local max - current max)
            local_norm *= expf(local_max - curr);
            local_max = curr;
        }
        // Add the current element's contribution
        local_norm += expf(curr - local_max);
    }
    __syncthreads();

    // store the local max for each thread in the shared memory
    // We have total of 256 threads, means we store 256 local maxes in smem
    smem[tid] = local_max;
    __syncthreads();

    // Now Reduce 'NUM_THREADS' local maxes to one global max
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            // compare element at tid and tid + stride, take maximum and store it in shared[tid]
            smem[tid] = max(smem[tid], smem[tid+stride]);
        }
        __syncthreads();
    }

    float global_max = smem[0];
    __syncthreads();

    // Each thread have its own local norm similar to local max
    // Apply the correction term to the local norm using exponential property
    // Now we have substracted global max for all threads
    smem[tid] = local_norm * expf(local_max - global_max);
    __syncthreads();
    
    // Now Reduce 'NUM_THREADS' local norms to one global norm
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            // compare element at tid and tid + stride, add both and store it in shared[tid]
            smem[tid] += smem[tid+stride];
        }
        __syncthreads();
    }

    float global_norm = smem[0];
    __syncthreads();

    // Compute softmax
    for (int i = tid; i < N; i += blockDim.x) {
        out_block[i] = expf(in_block[i] - global_max) / global_norm;
    }
    __syncthreads();
    
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    softmax_kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}