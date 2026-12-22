// The DFlash2 width policy's measured costs and yield (host only).
#include "../draft_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace l = gufo::models::lfm3;
namespace {
int failures = 0;
void Require(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}
bool Near(double a, double b, double tol) {
  return std::fabs(a - b) <= tol;
}

// Before a plain step is timed the short-context costs hold and a plain step
// is asked for; timed cycles fit the per-row increment of a deep context.
void TestCosts() {
  l::DraftCosts c;
  Require(!c.NeedsPlain(4096), "shallow requests draft at once");
  Require(c.NeedsPlain(l::DraftCosts::kDeep),
          "deep requests time a plain step first");
  Require(Near(c.Verify(5), 1.14 + 4 * 0.094, 1e-12), "short-context verify");
  c.Cycle(4, 50);  // not timed yet: ignored
  Require(Near(c.Verify(2) - c.Verify(1), 0.094, 1e-12), "untimed cycles");
  c.Plain(16);  // 128K: 16 ms a token, 8 ms a verified row
  Require(!c.NeedsPlain(l::DraftCosts::kDeep), "timed");
  for (int i = 0; i < 40; ++i)
    for (std::size_t rows : {2, 3, 4, 6})
      c.Cycle(rows, 16 * 1.3 + 8.0 * double(rows - 1));
  Require(Near(c.Verify(2) - c.Verify(1), 0.094 + 0.5 - 0.16, 1e-6),
          "fitted row cost: the growth over the short-context slope");
  Require(c.NeedsPlain(0), "re-times a plain step every kPlainEvery cycles");
  c.Plain(18);
  Require(!c.NeedsPlain(0), "re-timed");
  // Short context: a slope below the calibrated one keeps the calibration.
  l::DraftCosts s;
  s.Plain(9.4);
  for (int i = 0; i < 40; ++i)
    for (std::size_t rows : {2, 4, 7})
      s.Cycle(rows, 9.4 * 1.2 + 0.5 * double(rows - 1));
  Require(Near(s.Verify(2) - s.Verify(1), 0.094, 1e-12), "slope floor");
  // One width only: no slope to fit, the estimate stays.
  l::DraftCosts one;
  one.Plain(16);
  for (int i = 0; i < 40; ++i)
    one.Cycle(3, 40);
  Require(Near(one.Verify(2) - one.Verify(1), 0.094, 1e-12), "no spread");
}

// Deep context: verification rows cost more, so the same confidences verify
// fewer proposals, and none when each would cost more than it gains.
void TestWidth() {
  l::DraftCalibration cal;
  std::vector<float> p(15, 0.9f);
  l::DraftCosts shallow;
  l::DraftCosts deep;
  deep.Plain(16);
  for (int i = 0; i < 40; ++i)
    for (std::size_t rows : {2, 4})
      deep.Cycle(rows, 16 * 1.14 + 8.0 * double(rows - 1));
  const auto w_shallow = l::ChooseDraftWidth(p.data(), 15, cal, shallow);
  const auto w_deep = l::ChooseDraftWidth(p.data(), 15, cal, deep);
  Require(w_shallow > w_deep && w_deep > 0, "confident drafts: narrower deep");
  std::vector<float> weak(15, 0.3f);
  Require(l::ChooseDraftWidth(weak.data(), 15, cal, deep) == 0,
          "weak drafts at depth: decode plainly");
}

// Losing cycles pause drafting for kPause plain steps, then it probes again.
void TestYield() {
  l::DraftYield y;
  int cycles = 0;
  while (!y.Paused() && cycles < 100) {
    y.Observe(1, 2.0);
    ++cycles;
  }
  Require(cycles > 0 && cycles < 100, "losing cycles pause");
  int paused = 1;
  while (y.Paused())
    ++paused;
  Require(paused == l::DraftYield::kPause, "pause length");
  y.Observe(4, 1.5);
  Require(!y.Paused(), "a winning probe drafts on");
}

// Probes that keep losing double the pause up to kMaxPause; a winning cycle
// returns it to kPause.
void TestYieldBackoff() {
  l::DraftYield y;
  const auto pause = [&] {
    int n = 0;
    while (y.Paused())
      ++n;
    return n;
  };
  while (!y.Paused())
    y.Observe(1, 1.6);
  int expected = l::DraftYield::kPause;
  Require(pause() + 1 == expected, "first pause");
  for (int probe = 0; probe < 6; ++probe) {
    y.Observe(1, 1.6);  // one losing probe cycle pauses again
    expected = std::min(2 * expected, l::DraftYield::kMaxPause);
    Require(pause() == expected, "a losing probe doubles the pause");
  }
  y.Observe(4, 1.5);  // a winning probe
  Require(!y.Paused(), "drafts on");
  while (!y.Paused())
    y.Observe(1, 1.6);
  Require(pause() + 1 == l::DraftYield::kPause, "a win resets the pause");
}
}  // namespace

int main() {
  TestCosts();
  TestWidth();
  TestYield();
  TestYieldBackoff();
  if (failures)
    return 1;
  std::printf("draft policy checks passed\n");
  return 0;
}
