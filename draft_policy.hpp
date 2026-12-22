// Draft verification width for LFM3 DFlash2 drafting (host only).
//
// A cycle drafts the drafter's block (one pass, about a quarter of a decode
// step, whatever its length) and verifies the anchor plus the first W
// proposals in one Session::Verify, whose cost grows with W. W maximises the
// expected emitted tokens per cost: each proposal's draft probability, mapped
// through an acceptance calibration that learns from the outcomes, gives the
// chance its prefix survives. A request whose cycles stop beating one-token
// decoding decodes plainly for a while, then probes again. None of this
// changes a token: Verify is exact.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

namespace gufo::models::lfm3 {

// P(accepted | the drafter's probability) as running counts from a prior:
// tenths below 0.9, then bins by how close to 1.
class DraftCalibration {
public:
  static constexpr std::size_t kBins = 14;
  DraftCalibration() {
    // Inkling 2 Mini's greedy DFlash2 prior; the counts adapt within tens of
    // cycles.
    constexpr std::array<double, kBins> prior{0.10, 0.25, 0.22, 0.28, 0.44,
                                              0.50, 0.52, 0.64, 0.74, 0.82,
                                              0.89, 0.93, 0.98, 0.99};
    for (std::size_t b = 0; b < kBins; ++b) {
      seen_[b] = kPriorWeight;
      hit_[b] = kPriorWeight * prior[b];
    }
  }
  [[nodiscard]] double Estimate(float p) const {
    const auto b = Bin(p);
    return hit_[b] / seen_[b];
  }
  void Observe(float p, bool accepted) {
    const auto b = Bin(p);
    seen_[b] += 1;
    hit_[b] += accepted ? 1 : 0;
    if (seen_[b] > kWindow) {  // forget slowly
      seen_[b] *= 0.5;
      hit_[b] *= 0.5;
    }
  }

private:
  static constexpr double kPriorWeight = 16, kWindow = 1024;
  static std::size_t Bin(float p) {
    if (p < 0.9f)
      return std::size_t(std::clamp(p * 10.f, 0.f, 8.f));
    constexpr std::array<float, 4> edge{0.95f, 0.98f, 0.99f, 0.998f};
    std::size_t b = 9;
    for (const float e : edge)
      b += p >= e ? 1 : 0;
    return b;
  }
  std::array<double, kBins> seen_{}, hit_{};
};

// Costs in one-token decode steps: the drafter's pass and a verification of
// `rows` rows, base + row * (rows - 1). The constants are tuned for throughput
// at short context. Each verified row attends to the whole context on its own,
// so the per-row time grows with the depth (timed on Strix Halo: 0.16 plain
// steps at 4K, 0.26 at 32K, 0.5 at 128K). A request fits that slope to its
// timed cycles, in units of a timed plain step, and adds its growth beyond
// the short-context slope to the tuned per-row cost.
class DraftCosts {
public:
  static constexpr double kDraft = 0.26, kVerifyBase = 1.14, kVerifyRow = 0.094;
  // Steps between plain steps that re-time a plain step (the depth grows).
  static constexpr int kPlainEvery = 64;
  // From this position a request times a plain step before drafting: the
  // short-context costs no longer hold there.
  static constexpr std::size_t kDeep = 16384;
  // Whether the step at `position` should decode plainly to time one.
  [[nodiscard]] bool NeedsPlain(std::size_t position) const {
    return since_plain_ >= kPlainEvery || (plain_ms_ == 0 && position >= kDeep);
  }
  void Plain(double ms) {
    plain_ms_ = plain_ms_ == 0 ? ms : plain_ms_ + kRate * (ms - plain_ms_);
    since_plain_ = 0;
  }
  // A cycle's verification of `rows` rows took verify_ms.
  void Cycle(std::size_t rows, double verify_ms) {
    ++since_plain_;
    if (plain_ms_ == 0)
      return;
    // decayed least squares of steps over rows - 1
    const double x = double(rows - 1), y = verify_ms / plain_ms_;
    for (double* v : {&n_, &sx_, &sy_, &sxx_, &sxy_})
      *v *= kDecay;
    n_ += 1;
    sx_ += x;
    sy_ += y;
    sxx_ += x * x;
    sxy_ += x * y;
    const double var = sxx_ - sx_ * sx_ / n_;
    if (var > kMinSpread * n_)
      row_ =
          kVerifyRow + std::max(0.0, (sxy_ - sx_ * sy_ / n_) / var - kShortRow);
  }
  [[nodiscard]] double Draft() const { return kDraft; }
  [[nodiscard]] double Verify(std::size_t rows) const {
    return kVerifyBase + row_ * double(rows - 1);
  }

private:
  static constexpr double kRate = 0.25, kDecay = 0.95, kMinSpread = 0.5;
  // The slope timed at short context (4K on Strix Halo), where the policy's
  // constants were tuned for throughput: only the growth beyond it counts.
  static constexpr double kShortRow = 0.16;
  double plain_ms_ = 0, row_ = kVerifyRow;
  double n_ = 0, sx_ = 0, sy_ = 0, sxx_ = 0, sxy_ = 0;
  int since_plain_ = 0;
};

// The proposals (0 .. n) to verify after drafting n, given each one's draft
// probability: argmax over W of E[emitted] / (draft + Verify(W + 1)), W = 0
// meaning one plain decode of the anchor.
[[nodiscard]] inline std::size_t ChooseDraftWidth(const float* p, std::size_t n,
                                                  const DraftCalibration& cal,
                                                  const DraftCosts& cost) {
  double survive = 1, expect = 1, best_rate = 1 / (cost.Draft() + 1);
  std::size_t best = 0;
  for (std::size_t w = 1; w <= n; ++w) {
    survive *= cal.Estimate(p[w - 1]);
    expect += survive;
    const double rate = expect / (cost.Draft() + cost.Verify(w + 1));
    if (rate > best_rate) {
      best_rate = rate;
      best = w;
    }
  }
  return best;
}

// Whether a request's recent cycles beat one-token decoding: a running mean
// of emitted tokens per decode-step cost. Below one, the next tokens decode
// plainly before drafting probes again: kPause of them, doubling up to
// kMaxPause while the probes keep losing. A probe that loses its first cycle
// pauses again, so a request whose drafts never pay settles near one-token
// decoding instead of losing a few cycles every kPause tokens.
class DraftYield {
public:
  static constexpr int kPause = 16, kMaxPause = 256;
  void Observe(std::size_t emitted, double cost) {
    const double rate = double(emitted) / cost;
    rate_ += 0.2 * (rate - rate_);
    if (rate_ < 1) {
      pause_ = next_pause_;
      next_pause_ = std::min(2 * next_pause_, kMaxPause);
      rate_ = 1;  // the probe: one losing cycle pauses again
    } else if (rate >= 1)
      next_pause_ = kPause;
  }
  // Counts a plain step; whether drafting resumes on the next.
  [[nodiscard]] bool Paused() {
    if (pause_ == 0)
      return false;
    --pause_;
    return true;
  }

private:
  double rate_ = 1.2;
  int pause_ = 0, next_pause_ = kPause;
};

}  // namespace gufo::models::lfm3
