#include <hip/hip_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "verify_ops.hpp"

namespace gufo::models::lfm3::gpu {
namespace {
constexpr std::size_t kBlock = 32;
// ops.hip's Q8_0 block.
struct Q8_0Block {
  __half d;
  std::int8_t qs[kBlock];
};
static_assert(sizeof(Q8_0Block) == 34);
constexpr int kWaves = 8;

// R weight rows per wave against n inputs: for each input, the products and
// order of ops.hip's Q8_0DotRows (lane-strided blocks, a 32-value dot per
// block, the wave's xor reduction), so each sum equals a one-row GEMV's. A
// lane holds its R blocks as floats and streams each input's block through
// them, so one load of x feeds R products.
template<int R>
__device__ __forceinline__ void DotRows(const Q8_0Block* const (&rows)[R],
                                        const float* __restrict__ x,
                                        std::size_t K, int n, std::size_t lane,
                                        float (&out)[R][kVerifyRows]) {
  const std::size_t num_blocks = K / kBlock;
  float sum[R][kVerifyRows] = {};
  for (std::size_t b = lane; b < num_blocks; b += 32) {
    float w[R][kBlock], d[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const Q8_0Block* block = rows[r] ? rows[r] + b : rows[0] + b;
      d[r] = __half2float(block->d);
#pragma unroll
      for (int i = 0; i < int(kBlock); ++i)
        w[r][i] = static_cast<float>(block->qs[i]);
    }
#pragma unroll
    for (int t = 0; t < kVerifyRows; ++t)
      if (t < n) {
        const auto* xb =
            reinterpret_cast<const float4*>(x + t * K + b * kBlock);
        float dot[R] = {};
#pragma unroll
        for (int i = 0; i < int(kBlock) / 4; ++i) {
          const float4 v = xb[i];
#pragma unroll
          for (int r = 0; r < R; ++r) {
            dot[r] += w[r][4 * i] * v.x;
            dot[r] += w[r][4 * i + 1] * v.y;
            dot[r] += w[r][4 * i + 2] * v.z;
            dot[r] += w[r][4 * i + 3] * v.w;
          }
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
          sum[r][t] += d[r] * dot[r];
      }
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int t = 0; t < kVerifyRows; ++t) {
      for (int off = 16; off > 0; off >>= 1)
        sum[r][t] += __shfl_xor(sum[r][t], off);
      out[r][t] = sum[r][t];
    }
}

// y[t][m] = W[m] . x[t]: four rows per wave.
__launch_bounds__(kWaves * 32) __global__
    void Q8_0RowsGEMV(const void* __restrict__ W, const float* __restrict__ x,
                      float* __restrict__ y, std::size_t M, std::size_t K,
                      int n) {
  constexpr int R = 4;
  const std::size_t lane = threadIdx.x & 31u;
  const std::size_t m0 = (blockIdx.x * kWaves + (threadIdx.x >> 5u)) * R;
  if (m0 >= M)
    return;
  const auto* blocks = static_cast<const Q8_0Block*>(W);
  const Q8_0Block* rows[R];
#pragma unroll
  for (int r = 0; r < R; ++r)
    rows[r] = m0 + r < M ? blocks + (m0 + r) * (K / kBlock) : nullptr;
  float sum[R][kVerifyRows];
  DotRows(rows, x, K, n, lane, sum);
  if (lane == 0)
#pragma unroll
    for (int r = 0; r < R; ++r)
      if (m0 + r < M)
#pragma unroll
        for (int t = 0; t < kVerifyRows; ++t)
          if (t < n)
            y[t * M + m0 + r] = sum[r][t];
}

// out[t][m] = silu(gate[m] . x[t]) * (up[m] . x[t]), ops.hip's fused SwiGLU
// GEMV epilogue: the gate and up rows of two m in one wave.
__launch_bounds__(kWaves * 32) __global__
    void Q8_0RowsSwiGLU(const void* __restrict__ gate,
                        const void* __restrict__ up,
                        const float* __restrict__ x, float* __restrict__ out,
                        std::size_t M, std::size_t K, int n) {
  constexpr int kPairs = 2;
  const std::size_t lane = threadIdx.x & 31u;
  const std::size_t m0 = (blockIdx.x * kWaves + (threadIdx.x >> 5u)) * kPairs;
  if (m0 >= M)
    return;
  const auto* g = static_cast<const Q8_0Block*>(gate);
  const auto* u = static_cast<const Q8_0Block*>(up);
  const Q8_0Block* rows[2 * kPairs];
#pragma unroll
  for (int j = 0; j < kPairs; ++j) {
    const bool live = m0 + j < M;
    rows[2 * j] = live ? g + (m0 + j) * (K / kBlock) : nullptr;
    rows[2 * j + 1] = live ? u + (m0 + j) * (K / kBlock) : nullptr;
  }
  float sum[2 * kPairs][kVerifyRows];
  DotRows(rows, x, K, n, lane, sum);
  if (lane == 0)
#pragma unroll
    for (int j = 0; j < kPairs; ++j)
      if (m0 + j < M)
#pragma unroll
        for (int t = 0; t < kVerifyRows; ++t)
          if (t < n) {
            // BatchedSwiGLUActivationKernel's formula.
            const float gt = sum[2 * j][t];
            const float sig_g = 1.0F / (1.0F + expf(-gt));
            out[t * M + m0 + j] = (gt * sig_g) * sum[2 * j + 1][t];
          }
}

// ops.hip's ConvolutionHistory.
__global__ void ConvolutionHistory(const float* p, float* history, int n, int H,
                                   int L) {
  int ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= H)
    return;
  float past[31];
  for (int j = 0; j < L - 1; ++j) {
    int source = n - (L - 1) + j;
    past[j] = source >= 0 ? p[std::size_t(source) * 3 * H + ch] *
                                p[std::size_t(source) * 3 * H + 2 * H + ch]
                          : history[ch * (L - 1) + (L - 1) + source];
  }
  for (int j = 0; j < L - 1; ++j)
    history[ch * (L - 1) + j] = past[j];
}

__global__ void RingCopy(RingSlots rings, int position, int from, int n,
                         int capacity, bool restore) {
  const int layer = blockIdx.y;
  const int stride = rings.stride[layer];
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x +
                        std::size_t(from) * stride;
  if (i >= std::size_t(n) * stride)
    return;
  const std::size_t row = i / stride, e = i % stride;
  const std::size_t slot = std::size_t(position + row) % capacity;
  Half* ring = rings.ring[layer] + slot * stride + e;
  Half* saved = rings.saved[layer] + i;
  if (restore)
    *ring = *saved;
  else
    *saved = *ring;
}

bool AllQ8(std::span<const Output> outputs) {
  for (const auto& o : outputs)
    if (o.weight->type != core::GgmlType::kQ8_0 || o.weight->cols % kBlock)
      return false;
  return true;
}
void Check(hipError_t e) {
  if (e != hipSuccess)
    throw std::runtime_error(hipGetErrorString(e));
}
}  // namespace

void ProjectRows(std::span<const Output> outputs, const float* x, int n,
                 hipStream_t s) {
  if (n < 1 || n > kVerifyRows)
    throw std::invalid_argument("LFM3 verification rows");
  const auto K = outputs[0].weight->cols;
  if (!AllQ8(outputs)) {
    // One-row Project calls, as decode makes them.
    Output shifted[4];
    if (outputs.size() > 4)
      throw std::invalid_argument("LFM3 verification projections");
    for (int t = 0; t < n; ++t) {
      for (std::size_t j = 0; j < outputs.size(); ++j)
        shifted[j] = {
            outputs[j].weight,
            outputs[j].out + std::size_t(t) * outputs[j].weight->rows};
      Project(std::span<const Output>(shifted, outputs.size()),
              x + std::size_t(t) * K, 1, s, {});
    }
    return;
  }
  for (const auto& o : outputs) {
    const auto M = o.weight->rows;
    Q8_0RowsGEMV<<<(M + 4 * kWaves - 1) / (4 * kWaves), kWaves * 32, 0, s>>>(
        o.weight->data, x, o.out, M, K, n);
  }
  Check(hipGetLastError());
}

void DenseRows(const Tensor& w, const float* x, float* out, int n,
               hipStream_t s) {
  const Output o{&w, out};
  if (AllQ8({&o, 1}))
    return ProjectRows({&o, 1}, x, n, s);
  for (int t = 0; t < n; ++t)
    Dense(w, x + std::size_t(t) * w.cols, out + std::size_t(t) * w.rows, 1, s);
}

void ProjectFfnRows(const Tensor& gate, const Tensor& up, const Tensor& down,
                    const float* x, float* hidden, float* up_scratch,
                    float* out, int n, hipStream_t s) {
  if (n < 1 || n > kVerifyRows)
    throw std::invalid_argument("LFM3 verification rows");
  const Output pair[] = {{&gate, hidden}, {&up, up_scratch}};
  if (AllQ8(pair) && gate.rows == up.rows && gate.cols == up.cols) {
    const auto M = gate.rows;
    Q8_0RowsSwiGLU<<<(M + 2 * kWaves - 1) / (2 * kWaves), kWaves * 32, 0, s>>>(
        gate.data, up.data, x, hidden, M, gate.cols, n);
    Check(hipGetLastError());
  } else
    for (int t = 0; t < n; ++t)
      ProjectSwiGLU(gate, up, x + std::size_t(t) * gate.cols,
                    hidden + std::size_t(t) * gate.rows,
                    up_scratch + std::size_t(t) * gate.rows, 1, s, {});
  DenseRows(down, hidden, out, n, s);
}

void ConvolutionHistoryRows(const float* p, float* history, int n, int H, int L,
                            hipStream_t s) {
  if (n < 1)
    return;
  ConvolutionHistory<<<(H + 127) / 128, 128, 0, s>>>(p, history, n, H, L);
  Check(hipGetLastError());
}

void CopyRingSlots(const RingSlots& rings, int position, int from, int n,
                   int capacity, bool restore, hipStream_t s) {
  if (rings.count == 0 || from >= n)
    return;
  int widest = 0;
  for (int i = 0; i < rings.count; ++i)
    widest = std::max(widest, rings.stride[i]);
  const std::size_t items = std::size_t(n - from) * widest;
  RingCopy<<<dim3((items + 255) / 256, rings.count), 256, 0, s>>>(
      rings, position, from, n, capacity, restore);
  Check(hipGetLastError());
}
}  // namespace gufo::models::lfm3::gpu
