#ifndef GUFO_MODELS_LFM3_HIP_VERIFY_OPS_HPP_
#define GUFO_MODELS_LFM3_HIP_VERIFY_OPS_HPP_
// Speculative verification of up to kVerifyRows rows: each row's arithmetic
// is the one-token decode's (ops.hpp), so a verified row's logits equal those
// of decoding its tokens one at a time, bit for bit.
#include <hip/hip_runtime.h>

#include <span>

#include "ops.hpp"

namespace gufo::models::lfm3::gpu {
inline constexpr int kVerifyRows = 16;
// Project, ProjectFfn and Dense of n <= kVerifyRows rows as n one-row calls
// would compute them: Q8_0 weights are read once for every row, with the
// one-row GEMV's per-row sums; other types take one-row calls.
void ProjectRows(std::span<const Output> outputs, const float* x, int n,
                 hipStream_t stream);
void ProjectFfnRows(const Tensor& gate, const Tensor& up, const Tensor& down,
                    const float* x, float* hidden, float* up_scratch,
                    float* out, int n, hipStream_t stream);
void DenseRows(const Tensor& weight, const float* x, float* out, int n,
               hipStream_t stream);
// The history n rows of in_proj outputs (projection, [n][3 * hidden]) leave
// after the history before them: ShortConv's update.
void ConvolutionHistoryRows(const float* projection, float* history, int n,
                            int hidden, int width, hipStream_t stream);
// Sliding rings whose slots verification overwrites: count layers' K and V
// rings with `stride` halves per row, and their saved rows.
struct RingSlots {
  static constexpr int kMax = 16;
  Half* ring[kMax];
  Half* saved[kMax];
  int stride[kMax];
  int count = 0;
};
// Saves (restore false) or restores rows [from, n) of the slots of positions
// [position, position + n) in each ring of `capacity` rows.
void CopyRingSlots(const RingSlots& rings, int position, int from, int n,
                   int capacity, bool restore, hipStream_t stream);
}  // namespace gufo::models::lfm3::gpu
#endif
