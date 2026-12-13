#include <cuda_runtime.h>
#include <float.h>

__global__ void max_block_kernel(const float* input, float* block_maxes, int N) {
    // A block contain 256 threads, each threads process on (blocks) elements
    __shared__ float smem[256];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    // Load the block elements onto shared mem
    float val = -FLT_MAX;
    if (gid < N) {
        val = input[gid];
    }
    smem[tid] = val;
    __syncthreads();
    
    // Compute the partial maxima within a block; Reduce 256 values to single maxima
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        // compute the maximum of element located at tid and tid + stride
        if (tid < stride) {
            smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_maxes[blockIdx.x] = smem[0];
    }
    
}

__global__ void max_reduce_kernel(const float* __restrict__ block_maxes, float* __restrict__ global_max, int num_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    // 1. Grid-stride / per-thread max over block_maxes
    float thread_max = -INFINITY;
    for (int i = tid; i < num_blocks; i += stride) {
        thread_max = fmaxf(thread_max, block_maxes[i]);
    }

    // 2. Warp-level reduction using shuffle XOR
    unsigned int mask = 0xffffffffu;
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(mask, thread_max, offset);
        thread_max = fmaxf(thread_max, other);
  }

  // 3. Block-level reduction via shared memory across warps
    __shared__ float warp_maxes[32];  // supports up to 1024 threads/block (32 warps)
    int lane = threadIdx.x % warpSize;
    int warp_id = threadIdx.x / warpSize;
    int num_warps = (blockDim.x + warpSize - 1) / warpSize;

    if (lane == 0) {
        warp_maxes[warp_id] = thread_max;
    }
    __syncthreads();
    
    if (warp_id == 0) {
        float block_max = (lane < num_warps) ? warp_maxes[lane] : -FLT_MAX;
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(mask, block_max, offset);
        block_max = fmaxf(block_max, other);
    }

    // 4. Write final block maximum (use atomicMax if gridDim.x > 1)
    if (lane == 0) {
        *global_max = block_max;
    }
  }
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = 256;
    int blocks1 = (N + threads - 1) / threads;

    float* d_block_maxes = nullptr;
    cudaMalloc(&d_block_maxes, blocks1 * sizeof(float));

    max_block_kernel<<<blocks1, threads>>>(input, d_block_maxes, N);
    max_reduce_kernel<<<1, threads>>>(d_block_maxes, result, blocks1);

    cudaDeviceSynchronize();
    cudaFree(d_block_maxes);
}
