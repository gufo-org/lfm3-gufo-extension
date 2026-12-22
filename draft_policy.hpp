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

// Costs in one-token decode steps (Strix Halo, LFM3-1.7B Q8_0, short
// context): the drafter's pass, and a verification of `rows` rows.
inline constexpr double kDraftCost = 0.26;
[[nodiscard]] inline double VerifyCost(std::size_t rows) {
  return 1.14 + 0.094 * double(rows - 1);
}

// The proposals (0 .. n) to verify after drafting n, given each one's draft
// probability: argmax over W of E[emitted] / (draft + Verify(W + 1)), W = 0
// meaning one plain decode of the anchor.
[[nodiscard]] inline std::size_t ChooseDraftWidth(const float* p, std::size_t n,
                                                  const DraftCalibration& cal) {
  double survive = 1, expect = 1, best_rate = 1 / (kDraftCost + 1);
  std::size_t best = 0;
  for (std::size_t w = 1; w <= n; ++w) {
    survive *= cal.Estimate(p[w - 1]);
    expect += survive;
    const double rate = expect / (kDraftCost + VerifyCost(w + 1));
    if (rate > best_rate) {
      best_rate = rate;
      best = w;
    }
  }
  return best;
}

// Whether a request's recent cycles beat one-token decoding: a running mean
// of emitted tokens per decode-step cost. Below one, the next kPause tokens
// decode plainly before drafting probes again.
class DraftYield {
public:
  static constexpr int kPause = 16;
  void Observe(std::size_t emitted, double cost) {
    rate_ += 0.2 * (double(emitted) / cost - rate_);
    if (rate_ < 1) {
      pause_ = kPause;
      rate_ = 1.2;  // the probe after the pause starts afresh
    }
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
  int pause_ = 0;
};

}  // namespace gufo::models::lfm3
